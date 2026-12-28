"""
Pure-CPU (zero Modal cost) Mechanistic Circuit Dissection of DINOv3's White-Noise Ghost.
Runs on DINOv3 ViT-S/16 (12L x 6H = 72 heads) and DINOv3 ViT-B/16 (12L x 12H = 144 heads) in FP32.

Four clean, falsifiable circuit experiments:
  C1. Exact Residual-Stream Decomposition (Attention Heads vs. MLPs, verified reconstruction error < 1e-4)
  C2. Directional Prefix Circuit (Patch->Pref vs. Pref->Patch) & Per-Token ([CLS] vs Reg 0..3) Sufficiency/Necessity
  C3. Layer-Window Causal Localization (Fix Early L0..k vs. Fix Late Lk..11)
  C4. Surgical Non-Destructive Per-Head Symmetry Patching (Disjoint Discovery/Test splits + Random-Head Control)
"""
import json, os, time, types
import numpy as np
import torch
import timm
from timm.layers import apply_rot_embed_cat

torch.set_num_threads(8)
torch.manual_seed(42)
np.random.seed(42)


def build_toroidal_rope_2d(rope_tensor, H, W):
    half = rope_tensor.shape[-1] // 2
    sin_t = rope_tensor[:, :half].float().reshape(H, W, half)
    cos_t = rope_tensor[:, half:].float().reshape(H, W, half)
    ang = torch.atan2(sin_t, cos_t)
    dx = torch.atan2(torch.sin(ang[0, 1] - ang[0, 0]), torch.cos(ang[0, 1] - ang[0, 0]))
    dy = torch.atan2(torch.sin(ang[1, 0] - ang[0, 0]), torch.cos(ang[1, 0] - ang[0, 0]))
    step_x = 2.0 * np.pi / W
    step_y = 2.0 * np.pi / H
    kx = torch.round(dx / step_x) * step_x
    ky = torch.round(dy / step_y) * step_y
    ys = torch.arange(H, device=rope_tensor.device, dtype=torch.float32)[:, None, None]
    xs = torch.arange(W, device=rope_tensor.device, dtype=torch.float32)[None, :, None]
    new_ang = (ys * ky[None, None, :] + xs * kx[None, None, :]).reshape(H * W, half)
    return torch.cat([torch.sin(new_ang), torch.cos(new_ang)], dim=-1).to(rope_tensor.dtype)


def lin_eq4(feats_patch):
    """Exact normalized Lin et al. Eq. 4 split-half repeatability on (N, P, D)."""
    R = feats_patch.astype(np.float64)
    R = R - R.mean(axis=1, keepdims=True)
    N, P, D = R.shape
    half = N // 2
    mu_A = R[:half].mean(axis=0)
    mu_B = R[half:2 * half].mean(axis=0)
    inner = float(np.sum(mu_A * mu_B))
    mean_norm_sq = float(np.mean(np.sum(R * R, axis=(1, 2))))
    return round(inner / max(mean_norm_sq, 1e-12), 5), round(inner / P, 5)


def install_circuit_hooks(model):
    """
    Fine-grained per-layer, per-head, per-direction, per-prefix-token symmetry controller,
    plus exact per-head and per-MLP residual-stream capture (after LayerScale).
    """
    n_layers = len(model.blocks)
    n_heads = model.blocks[0].attn.num_heads
    npt = model.num_prefix_tokens

    state = {
        "tor_rope": None,
        # Per-(layer, head) boolean masks: True = apply toroidal / unrot for that head
        "tor_mask": np.zeros((n_layers, n_heads), dtype=bool),
        "unrot_p2pref_mask": np.zeros((n_layers, n_heads), dtype=bool),  # Patch Q -> Prefix K
        "unrot_pref2p_mask": np.zeros((n_layers, n_heads), dtype=bool),  # Prefix Q -> Patch K
        # Which prefix token indices [0..npt-1] get un-rotated when unrot mask is True
        "unrot_prefix_tokens": list(range(npt)),
        # Residual capture flag
        "capture": False,
        "head_contribs": {},  # (l, h) -> tensor (B, P, D) post-proj, post-ls1 (no bias)
        "attn_bias_contribs": {},  # l -> (D,)
        "mlp_contribs": {},   # l -> tensor (B, P, D) post-ls2
        "x0": None,
    }

    for li, blk in enumerate(model.blocks):
        def make_attn_fwd(layer_idx, attn, gamma_1):
            def fwd(self, x, rope=None, attn_mask=None, is_causal=False, **kwargs):
                B, N, C = x.shape
                H = self.num_heads
                dh = C // H
                if self.qkv is not None:
                    qkv = self.qkv(x).reshape(B, N, 3, H, dh).permute(2, 0, 3, 1, 4)
                    q, k, v = qkv.unbind(0)
                else:
                    q = self.q_proj(x).reshape(B, N, H, dh).transpose(1, 2)
                    k = self.k_proj(x).reshape(B, N, H, dh).transpose(1, 2)
                    v = self.v_proj(x).reshape(B, N, H, dh).transpose(1, 2)
                q, k = self.q_norm(q), self.k_norm(k)
                half = getattr(self, "rotate_half", False)
                scale = getattr(self, "scale", dh ** -0.5)

                tor_h = state["tor_mask"][layer_idx]
                p2p_h = state["unrot_p2pref_mask"][layer_idx]
                pr2p_h = state["unrot_pref2p_mask"][layer_idx]
                pref_idx = state["unrot_prefix_tokens"]

                # Compute native rotated Q, K
                if rope is not None:
                    q_nat = torch.cat([q[:, :, :npt, :], apply_rot_embed_cat(q[:, :, npt:, :], rope, half=half)], dim=2)
                    k_nat = torch.cat([k[:, :, :npt, :], apply_rot_embed_cat(k[:, :, npt:, :], rope, half=half)], dim=2)
                else:
                    q_nat, k_nat = q, k

                # Compute toroidal rotated Q, K if any head in this layer uses toroidal
                if tor_h.any() and state["tor_rope"] is not None:
                    tr = state["tor_rope"]
                    q_tor = torch.cat([q[:, :, :npt, :], apply_rot_embed_cat(q[:, :, npt:, :], tr, half=half)], dim=2)
                    k_tor = torch.cat([k[:, :, :npt, :], apply_rot_embed_cat(k[:, :, npt:, :], tr, half=half)], dim=2)
                    mask_t = torch.from_numpy(tor_h).to(x.device).view(1, H, 1, 1)
                    q_use = torch.where(mask_t, q_tor, q_nat)
                    k_use = torch.where(mask_t, k_tor, k_nat)
                else:
                    q_use, k_use = q_nat, k_nat

                logits = (q_use * scale) @ k_use.transpose(-2, -1)

                if (p2p_h.any() or pr2p_h.any()) and len(pref_idx) > 0:
                    logits_unrot = (q * scale) @ k.transpose(-2, -1)
                    if p2p_h.any():
                        h_idx = np.where(p2p_h)[0].tolist()
                        for hi in h_idx:
                            for pi in pref_idx:
                                logits[:, hi, npt:, pi] = logits_unrot[:, hi, npt:, pi]
                    if pr2p_h.any():
                        h_idx = np.where(pr2p_h)[0].tolist()
                        for hi in h_idx:
                            for pi in pref_idx:
                                logits[:, hi, pi, npt:] = logits_unrot[:, hi, pi, npt:]

                attn_w = logits.softmax(dim=-1)
                head_out = attn_w @ v  # (B, H, N, dh)

                if state["capture"]:
                    # Exact per-head residual contribution after W_O and gamma_1 (excluding spatial-constant proj bias)
                    W_O = self.proj.weight  # (C, C)
                    g1 = gamma_1 if gamma_1 is not None else torch.ones(C, device=x.device)
                    for hi in range(H):
                        ho_p = head_out[:, hi, npt:, :]  # (B, P, dh)
                        W_h = W_O[:, hi * dh:(hi + 1) * dh]  # (C, dh)
                        contrib = (ho_p @ W_h.T) * g1
                        state["head_contribs"][(layer_idx, hi)] = contrib.detach()

                out = head_out.transpose(1, 2).reshape(B, N, C)
                out = self.norm(out)
                return self.proj_drop(self.proj(out))
            return fwd

        blk.attn.forward = types.MethodType(make_attn_fwd(li, blk.attn, blk.gamma_1), blk.attn)

        def make_blk_fwd(layer_idx, orig_blk):
            def fwd(self, x, rope=None, attn_mask=None, is_causal=False):
                if state["capture"] and layer_idx == 0:
                    state["x0"] = x[:, npt:, :].detach()
                x_attn = self.attn(self.norm1(x), rope=rope, attn_mask=attn_mask, is_causal=is_causal)
                if self.gamma_1 is not None:
                    x_attn = self.gamma_1 * x_attn
                x = x + self.drop_path1(x_attn)
                x_mlp = self.mlp(self.norm2(x))
                if self.gamma_2 is not None:
                    x_mlp = self.gamma_2 * x_mlp
                if state["capture"]:
                    state["mlp_contribs"][layer_idx] = x_mlp[:, npt:, :].detach()
                x = x + self.drop_path2(x_mlp)
                return x
            return fwd

        blk.forward = types.MethodType(make_blk_fwd(li, blk), blk)

    return state


def run_model_circuit(mname, timm_id):
    t0 = time.time()
    print(f"\n================ {mname} ({timm_id}) ================")
    model = timm.create_model(timm_id, pretrained=True).float().eval()
    n_layers = len(model.blocks)
    n_heads = model.blocks[0].attn.num_heads
    npt = model.num_prefix_tokens
    G = 16

    state = install_circuit_hooks(model)
    native_rope = model.rope.get_embed((G, G))
    state["tor_rope"] = build_toroidal_rope_2d(native_rope, G, G)

    # Disjoint Discovery (16) and Held-Out Test (16) noise splits
    torch.manual_seed(101)
    x_disc = torch.randn(16, 3, 256, 256)
    torch.manual_seed(202)
    x_test = torch.randn(16, 3, 256, 256)

    def set_global(tor=False, p2p=False, pr2p=False, pref_tokens=None):
        state["tor_mask"][:] = tor
        state["unrot_p2pref_mask"][:] = p2p
        state["unrot_pref2p_mask"][:] = pr2p
        state["unrot_prefix_tokens"] = list(range(npt)) if pref_tokens is None else list(pref_tokens)

    def get_feats(x_in, bs=8):
        outs = []
        with torch.no_grad():
            for i in range(0, len(x_in), bs):
                outs.append(model.forward_features(x_in[i:i+bs])[:, npt:, :].numpy())
        return np.concatenate(outs, axis=0)

    out = {"model": mname, "n_layers": n_layers, "n_heads": n_heads, "n_prefix_tokens": npt}

    # ------------------------------------------------------------------
    # C1. EXACT RESIDUAL-STREAM DECOMPOSITION (Attention Heads vs. MLPs)
    # ------------------------------------------------------------------
    set_global(False, False, False)
    state["capture"] = True

    def capture_split(x_in):
        head_sum = {(l, h): [] for l in range(n_layers) for h in range(n_heads)}
        mlp_sum = {l: [] for l in range(n_layers)}
        x0_list, pre_norm_list, post_norm_list = [], [], []
        with torch.no_grad():
            for i in range(0, len(x_in), 8):
                xb = x_in[i:i+8]
                # Manual pre-final-norm forward matching model.forward_features
                x = model.patch_embed(xb)
                x, rot_pos_embed = model._pos_embed(x)
                for blk in model.blocks:
                    x = blk(x, rope=rot_pos_embed)
                pre_norm = x[:, npt:, :].clone()
                post_norm = model.norm(x)[:, npt:, :].clone()
                x0_list.append(state["x0"].numpy())
                pre_norm_list.append(pre_norm.numpy())
                post_norm_list.append(post_norm.numpy())
                for k, v in state["head_contribs"].items():
                    head_sum[k].append(v.numpy())
                for l, v in state["mlp_contribs"].items():
                    mlp_sum[l].append(v.numpy())
        x0 = np.concatenate(x0_list, axis=0)
        pre_n = np.concatenate(pre_norm_list, axis=0)
        post_n = np.concatenate(post_norm_list, axis=0)
        heads = {k: np.concatenate(v, axis=0) for k, v in head_sum.items()}
        mlps = {l: np.concatenate(v, axis=0) for l, v in mlp_sum.items()}
        return x0, pre_n, post_n, heads, mlps

    x0_d, pre_d, post_d, heads_d, mlps_d = capture_split(x_disc)
    x0_t, pre_t, post_t, heads_t, mlps_t = capture_split(x_test)
    state["capture"] = False

    # Verify exact spatial-centered residual reconstruction (proj biases cancel on spatial centering!)
    def sc(arr):
        return arr - arr.mean(axis=1, keepdims=True)

    recon = sc(x0_t).copy()
    for v in heads_t.values():
        recon += sc(v)
    for v in mlps_t.values():
        recon += sc(v)
    recon_err = float(np.max(np.abs(recon - sc(pre_t))))
    print(f"  [C1] Exact spatial-centered residual reconstruction max err = {recon_err:.2e}")

    # Compute exact fractional contribution of every component to the Test-split pre-norm template T_test
    # T_disc = mean(sc(pre_d)), T_test = mean(sc(pre_t)); inner product <mean(comp_test), T_disc> / <T_test, T_disc>
    # Using disjoint T_disc as the template direction prevents self-noise overfitting!
    T_disc = sc(pre_d).mean(axis=0)  # (P, D)
    T_test = sc(pre_t).mean(axis=0)  # (P, D)
    denom = float(np.sum(T_test * T_disc))

    x0_frac = float(np.sum(sc(x0_t).mean(axis=0) * T_disc)) / denom
    head_fracs = {}
    layer_attn_fracs = []
    layer_mlp_fracs = []
    for l in range(n_layers):
        la = 0.0
        for h in range(n_heads):
            f = float(np.sum(sc(heads_t[(l, h)]).mean(axis=0) * T_disc)) / denom
            head_fracs[(l, h)] = f
            la += f
        lm = float(np.sum(sc(mlps_t[l]).mean(axis=0) * T_disc)) / denom
        layer_attn_fracs.append(round(la * 100.0, 2))
        layer_mlp_fracs.append(round(lm * 100.0, 2))

    total_attn_pct = round(sum(layer_attn_fracs), 2)
    total_mlp_pct = round(sum(layer_mlp_fracs), 2)
    print(f"  [C1] Direct template share: x0={x0_frac*100:.2f}%, ALL Attn={total_attn_pct:.2f}%, ALL MLP={total_mlp_pct:.2f}% (sum={x0_frac*100+total_attn_pct+total_mlp_pct:.2f}%)")
    print(f"       Per-layer Attn%: {layer_attn_fracs}")
    print(f"       Per-layer MLP% : {layer_mlp_fracs}")

    # Rank heads on DISCOVERY split (no test leakage!) using <mean(head_disc), T_disc>
    head_scores_disc = []
    for l in range(n_layers):
        for h in range(n_heads):
            sc_h = float(np.sum(sc(heads_d[(l, h)]).mean(axis=0) * T_disc)) / float(np.sum(T_disc * T_disc))
            head_scores_disc.append((sc_h, l, h))
    head_scores_disc.sort(key=lambda t: abs(t[0]), reverse=True)
    top10_direct = [(f"L{l}H{h}", round(s * 100, 2), round(head_fracs[(l, h)] * 100, 2)) for s, l, h in head_scores_disc[:10]]
    print(f"       Top-10 direct heads (disc%, test%): {top10_direct[:6]}")

    out["C1_residual_decomp"] = {
        "recon_max_err": recon_err,
        "x0_pct": round(x0_frac * 100.0, 3),
        "total_attn_pct": total_attn_pct,
        "total_mlp_pct": total_mlp_pct,
        "layer_attn_pct": layer_attn_fracs,
        "layer_mlp_pct": layer_mlp_fracs,
        "top10_direct_heads": top10_direct,
    }

    # ------------------------------------------------------------------
    # C2. DIRECTIONAL PREFIX CIRCUIT & PER-TOKEN ([CLS] vs Reg 0..3)
    # ------------------------------------------------------------------
    c2 = {}
    for name, p2p, pr2p in [
        ("toroidal_only_both_rot", False, False),
        ("unrot_PatchQ_to_PrefK_only", True, False),
        ("unrot_PrefQ_to_PatchK_only", False, True),
        ("unrot_both_directions", True, True),
    ]:
        set_global(tor=True, p2p=p2p, pr2p=pr2p)
        eq4, e_num = lin_eq4(get_feats(x_test))
        c2[name] = {"lin_eq4": eq4, "E_num": e_num}
        print(f"  [C2-dir] {name:30s}: lin_eq4={eq4:+.4f}  E_num={e_num:7.4f}")

    # Per-prefix-token sufficiency (from both_fixed=0, let ONLY token i stay rotated!)
    tok_names = ["CLS"] + [f"Reg{i}" for i in range(npt - 1)]
    c2_tok_suff = {}
    for ti, tname in enumerate(tok_names):
        # Unrotate all prefix tokens EXCEPT ti
        unrot_list = [j for j in range(npt) if j != ti]
        set_global(tor=True, p2p=True, pr2p=True, pref_tokens=unrot_list)
        eq4, e_num = lin_eq4(get_feats(x_test))
        c2_tok_suff[f"only_{tname}_rotated"] = {"lin_eq4": eq4, "E_num": e_num}
        print(f"  [C2-tok] only {tname:5s} rotated : lin_eq4={eq4:+.4f}  E_num={e_num:7.4f}")

    # Also test: ONLY CLS unrotated (all 4 regs rotated) vs ALL 4 regs unrotated (only CLS rotated is above)
    set_global(tor=True, p2p=True, pr2p=True, pref_tokens=[0])
    eq4_regs_only, e_regs_only = lin_eq4(get_feats(x_test))
    c2_tok_suff["all_4_regs_rotated_CLS_fixed"] = {"lin_eq4": eq4_regs_only, "E_num": e_regs_only}
    print(f"  [C2-tok] all 4 Regs rotated (CLS fixed): lin_eq4={eq4_regs_only:+.4f}  E_num={e_regs_only:7.4f}")

    out["C2_prefix_circuit"] = {"directions": c2, "per_token_sufficiency": c2_tok_suff}

    # ------------------------------------------------------------------
    # C3. LAYER-WINDOW CAUSAL LOCALIZATION (Early Seed vs. Self-Regenerating)
    # ------------------------------------------------------------------
    set_global(False, False, False)
    base_eq4, base_enum = lin_eq4(get_feats(x_test))
    fix_early = []  # fix layers 0..k
    fix_late = []   # fix layers k..11
    for k in range(n_layers):
        # Fix 0..k
        set_global(False, False, False)
        state["tor_mask"][:k+1, :] = True
        state["unrot_p2pref_mask"][:k+1, :] = True
        state["unrot_pref2p_mask"][:k+1, :] = True
        eq4_e, en_e = lin_eq4(get_feats(x_test))
        fix_early.append({"layers": f"L0..L{k}", "lin_eq4": eq4_e, "E_num": en_e})

        # Fix k..11
        set_global(False, False, False)
        state["tor_mask"][k:, :] = True
        state["unrot_p2pref_mask"][k:, :] = True
        state["unrot_pref2p_mask"][k:, :] = True
        eq4_l, en_l = lin_eq4(get_feats(x_test))
        fix_late.append({"layers": f"L{k}..L{n_layers-1}", "lin_eq4": eq4_l, "E_num": en_l})

    print(f"  [C3] Fix Early L0..k  lin_eq4: {[round(d['lin_eq4'], 3) for d in fix_early]}")
    print(f"  [C3] Fix Late  Lk..11 lin_eq4: {[round(d['lin_eq4'], 3) for d in fix_late]}")
    out["C3_layer_localization"] = {"baseline_lin_eq4": base_eq4, "fix_early": fix_early, "fix_late": fix_late}

    # ------------------------------------------------------------------
    # C4. SURGICAL NON-DESTRUCTIVE PER-HEAD CIRCUIT PATCHING (Disjoint Discovery/Test)
    # ------------------------------------------------------------------
    # Rank every head by its single-head causal sufficiency on DISCOVERY split:
    # From both_fixed (0.000), turn ON standard symmetry-breaking for ONLY head (l, h)
    # (Using 8 discovery noise images for speed; 72 or 144 heads takes ~10-20s on CPU!)
    x_disc8 = x_disc[:8]
    head_causal_disc = []
    for l in range(n_layers):
        for h in range(n_heads):
            set_global(True, True, True)
            state["tor_mask"][l, h] = False
            state["unrot_p2pref_mask"][l, h] = False
            state["unrot_pref2p_mask"][l, h] = False
            eq4_h, en_h = lin_eq4(get_feats(x_disc8, bs=8))
            head_causal_disc.append((eq4_h, en_h, l, h))
    head_causal_disc.sort(key=lambda t: t[0], reverse=True)
    top10_causal = [(f"L{l}H{h}", round(eq, 4), round(en, 4)) for eq, en, l, h in head_causal_disc[:10]]
    print(f"  [C4] Top-10 single-head causal ghost generators (Discovery): {top10_causal[:6]}")

    # Evaluate Top-k Sufficiency & Necessity on HELD-OUT TEST split (N=16) vs 3 random seeds!
    total_H = n_layers * n_heads
    ks = [1, 3, 6, 12, max(1, total_H // 4), max(1, total_H // 2)]
    c4_curve = []
    for k in ks:
        top_heads = [(l, h) for _, _, l, h in head_causal_disc[:k]]

        # Sufficiency: from both_fixed, turn ON standard symmetry-breaking in ONLY top-k heads
        set_global(True, True, True)
        for l, h in top_heads:
            state["tor_mask"][l, h] = False
            state["unrot_p2pref_mask"][l, h] = False
            state["unrot_pref2p_mask"][l, h] = False
        suff_eq4, suff_en = lin_eq4(get_feats(x_test))

        # Necessity: from standard, fix ONLY top-k heads
        set_global(False, False, False)
        for l, h in top_heads:
            state["tor_mask"][l, h] = True
            state["unrot_p2pref_mask"][l, h] = True
            state["unrot_pref2p_mask"][l, h] = True
        nec_eq4, nec_en = lin_eq4(get_feats(x_test))

        # Random-k baseline (3 seeds)
        rng = np.random.RandomState(42 + k)
        all_lh = [(l, h) for l in range(n_layers) for h in range(n_heads)]
        r_suff, r_nec = [], []
        for _ in range(3):
            idx = rng.choice(len(all_lh), size=k, replace=False)
            r_heads = [all_lh[i] for i in idx]
            set_global(True, True, True)
            for l, h in r_heads:
                state["tor_mask"][l, h] = False
                state["unrot_p2pref_mask"][l, h] = False
                state["unrot_pref2p_mask"][l, h] = False
            r_suff.append(lin_eq4(get_feats(x_test))[0])

            set_global(False, False, False)
            for l, h in r_heads:
                state["tor_mask"][l, h] = True
                state["unrot_p2pref_mask"][l, h] = True
                state["unrot_pref2p_mask"][l, h] = True
            r_nec.append(lin_eq4(get_feats(x_test))[0])

        row = {
            "k": k, "pct_heads": round(100.0 * k / total_H, 1),
            "suff_top_eq4": suff_eq4, "suff_rand_eq4": round(float(np.mean(r_suff)), 4),
            "nec_top_eq4": nec_eq4, "nec_rand_eq4": round(float(np.mean(r_nec)), 4),
        }
        c4_curve.append(row)
        print(f"  [C4] k={k:2d} ({row['pct_heads']:4.1f}%): Suff top={suff_eq4:+.4f} (rand {row['suff_rand_eq4']:+.4f}) | Nec top={nec_eq4:+.4f} (rand {row['nec_rand_eq4']:+.4f})")

    out["C4_per_head_circuit"] = {
        "top10_causal_heads_disc": top10_causal,
        "curve_test": c4_curve,
    }
    out["elapsed_s"] = round(time.time() - t0, 1)
    print(f"  Done {mname} in {out['elapsed_s']}s")
    return out


if __name__ == "__main__":
    os.makedirs("/home/ubuntu/repos/dinov3-interp/results/ghost_circuit_cpu", exist_ok=True)
    res = {}
    res["dinov3_vits16"] = run_model_circuit("dinov3_vits16", "vit_small_patch16_dinov3.lvd1689m")
    res["dinov3_vitb16"] = run_model_circuit("dinov3_vitb16", "vit_base_patch16_dinov3.lvd1689m")
    path = "/home/ubuntu/repos/dinov3-interp/results/ghost_circuit_cpu/results.json"
    with open(path, "w") as f:
        json.dump(res, f, indent=2)
    print("Saved ->", path)
