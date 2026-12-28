"""
Unified CPU Verification Suite answering ALL THREE adversarial Ultra audits ($0 Modal cost):
  U1: Single-image white-noise PCA & Moran's I (removed vs phase-unanchored?) + RoPE frequency table
  U2: Non-cyclic shifted-crop correspondence (Raw vs Raw+PSC vs Prefix-Only vs Both Fixed)
  U3: Cross-image positional false matches with 180-deg rotation control (INSID3-style)
  U4: TokenCut gap diagnosis (border-touching vs interior GT boxes, Raw-PSC applied to Both)
  U5: Circuit audit controls (per-image cyclic shift equivariance in 4 C2 directions on noise & photos;
      layer-by-layer unnormalized template energy ||T_l||^2 for C3 gain check)
"""
import os, sys, json, time, math
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import timm
from timm.layers.pos_embed_sincos import apply_rot_embed_cat

sys.path.insert(0, "/home/ubuntu/repos/dinov3-interp/src")
from exp_tokencut_lin2026 import (
    load_voc07_trainval, preprocess_native, build_toroidal_rope_2d,
    lin_moran_z, fit_psc, apply_psc, max_iou, IMAGENET_MEAN, IMAGENET_STD
)
from exp_tokencut_voc07_clean import official_tokencut_bbox, paired_bootstrap_ci

torch.set_num_threads(8)


def install_flexible_hooks(model):
    """Supports separate Patch->Prefix and Prefix->Patch un-rotation, layer masks,
    final-layer key capture, and layer-by-layer residual capture."""
    npt = model.num_prefix_tokens
    n_layers = len(model.blocks)
    state = {
        "tor_layers": [False] * n_layers,
        "p2pref_layers": [False] * n_layers,
        "pref2p_layers": [False] * n_layers,
        "grid_hw": (16, 16),
        "last_k_pre": None,
        "capture_layers": False,
        "layer_outs": [],
        "raw_rope_sample": None,
    }

    for li, blk in enumerate(model.blocks):
        attn = blk.attn
        is_last = (li == n_layers - 1)

        def make_attn_fwd(attn_mod, layer_idx, is_last_layer):
            def attn_fwd(x, rope=None, attn_mask=None, is_causal=False):
                B, N, C = x.shape
                nh = attn_mod.num_heads
                dh = C // nh
                if attn_mod.q_bias is None:
                    qkv = attn_mod.qkv(x)
                else:
                    qkv_bias = torch.cat((attn_mod.q_bias, attn_mod.k_bias, attn_mod.v_bias))
                    if attn_mod.qkv_bias_separate:
                        qkv = attn_mod.qkv(x) + qkv_bias
                    else:
                        qkv = F.linear(x, weight=attn_mod.qkv.weight, bias=qkv_bias)
                qkv = qkv.reshape(B, N, 3, nh, dh).permute(2, 0, 3, 1, 4)
                q_raw, k_raw, v = qkv.unbind(0)
                q_raw, k_raw = attn_mod.q_norm(q_raw), attn_mod.k_norm(k_raw)

                if is_last_layer:
                    state["last_k_pre"] = (
                        k_raw[:, :, npt:, :].permute(0, 2, 1, 3).reshape(B, N - npt, C).detach().numpy()
                    )
                if layer_idx == 0 and rope is not None and state["raw_rope_sample"] is None:
                    state["raw_rope_sample"] = rope.detach().clone()

                rope_use = rope
                if rope is not None and state["tor_layers"][layer_idx]:
                    H_p, W_p = state["grid_hw"]
                    rope_use = build_toroidal_rope_2d(rope, H_p, W_p)

                if rope_use is not None:
                    half = getattr(attn_mod, "rotate_half", False)
                    q_rot = torch.cat(
                        [q_raw[:, :, :npt, :], apply_rot_embed_cat(q_raw[:, :, npt:, :], rope_use, half=half)],
                        dim=2,
                    ).type_as(v)
                    k_rot = torch.cat(
                        [k_raw[:, :, :npt, :], apply_rot_embed_cat(k_raw[:, :, npt:, :], rope_use, half=half)],
                        dim=2,
                    ).type_as(v)
                else:
                    q_rot, k_rot = q_raw, k_raw

                u_p2p = state["p2pref_layers"][layer_idx]
                u_pr2p = state["pref2p_layers"][layer_idx]
                if not u_p2p and not u_pr2p:
                    out = F.scaled_dot_product_attention(q_rot, k_rot, v, attn_mask=attn_mask, is_causal=is_causal)
                else:
                    logits = torch.matmul(q_rot * attn_mod.scale, k_rot.transpose(-2, -1))
                    if u_p2p:
                        logits[:, :, npt:, :npt] = torch.matmul(
                            q_raw[:, :, npt:, :] * attn_mod.scale, k_raw[:, :, :npt, :].transpose(-2, -1)
                        )
                    if u_pr2p:
                        logits[:, :, :npt, npt:] = torch.matmul(
                            q_raw[:, :, :npt, :] * attn_mod.scale, k_raw[:, :, npt:, :].transpose(-2, -1)
                        )
                    if attn_mask is not None:
                        logits = logits + attn_mask
                    out = torch.matmul(logits.softmax(dim=-1), v)

                out = out.transpose(1, 2).reshape(B, N, C)
                out = attn_mod.norm(out)
                out = attn_mod.proj(out)
                return out
            return attn_fwd

        attn.forward = make_attn_fwd(attn, li, is_last)

        def make_blk_hook(layer_idx):
            def hk(mod, inp, out):
                if state["capture_layers"]:
                    state["layer_outs"].append(out[:, npt:, :].detach().numpy())
            return hk
        blk.register_forward_hook(make_blk_hook(li))

    return state


def set_arm(state, n_layers, tor=False, p2pref=False, pref2p=False):
    state["tor_layers"] = [tor] * n_layers
    state["p2pref_layers"] = [p2pref] * n_layers
    state["pref2p_layers"] = [pref2p] * n_layers


def load_pil_arr(img_path):
    return np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0


def to_tensor(arr):
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)


def main():
    t0 = time.time()
    os.makedirs("/home/ubuntu/repos/dinov3-interp/results/ultra_cpu_suite", exist_ok=True)
    model_name = "vit_small_patch16_dinov3.lvd1689m"
    print(f"Loading {model_name}...", flush=True)
    model = timm.create_model(model_name, pretrained=True, dynamic_img_size=True).float().eval()
    npt = model.num_prefix_tokens
    n_layers = len(model.blocks)
    state = install_flexible_hooks(model)

    # Calibrate PSC on 1 white-noise image (448x448, exact Lin et al.)
    torch.manual_seed(0)
    raw_n448 = torch.clamp(0.2 * torch.randn(1, 3, 448, 448) + 0.5, 0.0, 1.0)
    x_n448 = (raw_n448 - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    set_arm(state, n_layers, False, False, False)
    state["grid_hw"] = (28, 28)
    with torch.no_grad():
        out_n448 = model.forward_features(x_n448)[0, npt:].numpy()
    k_n448 = state["last_k_pre"][0]
    Vs_k16, al_k16, _, _ = fit_psc(k_n448, (28, 28), fixed_s=16)
    Vs_o, al_o, s_o, _ = fit_psc(out_n448, (28, 28), mode="leading_run")

    results = {}

    # =========================================================================
    # U1: Single-image PCA & Moran's I (removed vs phase-unanchored?) + RoPE table
    # =========================================================================
    print("\n=== U1: Single-Image White-Noise PCA & Moran's I (32 images, 256x256) ===", flush=True)
    torch.manual_seed(123)
    noise32 = torch.randn(32, 3, 256, 256)
    state["grid_hw"] = (16, 16)
    state["raw_rope_sample"] = None
    u1_res = {}
    for arm_name, tor, p2p, pr2p in [
        ("raw", False, False, False),
        ("prefix_only", False, True, True),
        ("toroidal_only", True, False, False),
        ("both_fixed", True, True, True),
    ]:
        set_arm(state, n_layers, tor, p2p, pr2p)
        with torch.no_grad():
            outs = model.forward_features(noise32)[:, npt:, :].numpy()  # (32, 256, 384)
        ks = state["last_k_pre"]  # (32, 256, 384)

        arm_dict = {}
        for feat_label, F_all in [("final_out", outs), ("final_k", ks)]:
            top8_var = []
            pc1_z, top8_mean_z = [], []
            # Mean template energy & Eq.4
            R_all = F_all - F_all.mean(axis=1, keepdims=True)
            T_half1 = R_all[:16].mean(axis=0)
            T_half2 = R_all[16:].mean(axis=0)
            eq4 = float(np.sum(T_half1 * T_half2) / max(np.sqrt(np.sum(T_half1**2) * np.sum(T_half2**2)), 1e-12))
            tmpl_energy = float(np.mean(np.sum(R_all.mean(axis=0)**2, axis=-1)))
            total_energy = float(np.mean(np.sum(R_all**2, axis=-1)))
            for i in range(32):
                R = R_all[i]
                U, S, Vt = np.linalg.svd(R, full_matrices=False)
                ev = S**2
                top8_var.append(float(ev[:8].sum() / max(ev.sum(), 1e-12)))
                zs = [lin_moran_z((R @ Vt[j]).reshape(16, 16)) for j in range(8)]
                pc1_z.append(zs[0])
                top8_mean_z.append(float(np.mean(zs)))
            arm_dict[feat_label] = {
                "eq4": round(eq4, 4),
                "tmpl_energy": round(tmpl_energy, 4),
                "total_energy": round(total_energy, 4),
                "tmpl_frac": round(tmpl_energy / max(total_energy, 1e-12), 4),
                "single_img_top8_var_mean": round(float(np.mean(top8_var)), 4),
                "single_img_pc1_moran_z_mean": round(float(np.mean(pc1_z)), 2),
                "single_img_top8_moran_z_mean": round(float(np.mean(top8_mean_z)), 2),
            }
        u1_res[arm_name] = arm_dict
        print(
            f"  {arm_name:14s} | OUT: eq4={arm_dict['final_out']['eq4']:+.4f}, top8_var={arm_dict['final_out']['single_img_top8_var_mean']:.3f}, "
            f"pc1_z={arm_dict['final_out']['single_img_pc1_moran_z_mean']:5.2f}, top8_z={arm_dict['final_out']['single_img_top8_moran_z_mean']:5.2f} | "
            f"KEY: eq4={arm_dict['final_k']['eq4']:+.4f}, pc1_z={arm_dict['final_k']['single_img_pc1_moran_z_mean']:5.2f}, top8_z={arm_dict['final_k']['single_img_top8_moran_z_mean']:5.2f}",
            flush=True,
        )

    # RoPE per-channel frequency table (at 16x16 grid)
    rope16 = state["raw_rope_sample"]
    D_r = rope16.shape[-1]
    half_r = D_r // 2
    theta = torch.atan2(rope16[..., :half_r], rope16[..., half_r:]).reshape(16, 16, half_r)
    dy = torch.atan2(torch.sin(theta[1:] - theta[:-1]), torch.cos(theta[1:] - theta[:-1])).mean(dim=(0, 1))
    dx = torch.atan2(torch.sin(theta[:, 1:] - theta[:, :-1]), torch.cos(theta[:, 1:] - theta[:, :-1])).mean(dim=(0, 1))
    cycles_y = (dy * 16 / (2 * math.pi)).numpy()
    cycles_x = (dx * 16 / (2 * math.pi)).numpy()
    ky = np.round(cycles_y).astype(int)
    kx = np.round(cycles_x).astype(int)
    n_zero_y = int(np.sum((np.abs(cycles_y) > 1e-4) & (ky == 0)))
    n_zero_x = int(np.sum((np.abs(cycles_x) > 1e-4) & (kx == 0)))
    n_active_y = int(np.sum(np.abs(cycles_y) > 1e-4))
    n_active_x = int(np.sum(np.abs(cycles_x) > 1e-4))
    print(f"  RoPE 16x16 channels: y active={n_active_y}, zeroed_by_round={n_zero_y}; x active={n_active_x}, zeroed_by_round={n_zero_x}")
    print(f"  y cycles/img: {[round(float(c), 3) for c in cycles_y if abs(c) > 1e-4]}")
    print(f"  y snapped k : {[int(k) for c, k in zip(cycles_y, ky) if abs(c) > 1e-4]}")
    results["U1_single_img_noise"] = u1_res
    results["U1_rope_channels"] = {
        "n_active_y": n_active_y, "n_zeroed_y": n_zero_y,
        "n_active_x": n_active_x, "n_zeroed_x": n_zero_x,
        "y_cycles": [round(float(c), 4) for c in cycles_y if abs(c) > 1e-4],
        "y_snapped_k": [int(k) for c, k in zip(cycles_y, ky) if abs(c) > 1e-4],
    }

    # =========================================================================
    # U2: Non-cyclic Shifted-Crop Correspondence (N=150 VOC07 images >= 336px)
    # =========================================================================
    print("\n=== U2: Non-Cyclic Shifted-Crop Correspondence ((3,5) patch shift, 256x256 crops) ===", flush=True)
    all_voc = load_voc07_trainval(limit=1000, seed=0)
    crop_imgs = []
    for img_id, img_path, _ in all_voc:
        arr = load_pil_arr(img_path)
        if arr.shape[0] >= 336 and arr.shape[1] >= 336:
            crop_imgs.append((img_id, arr))
        if len(crop_imgs) >= 120:
            break
    print(f"  Loaded {len(crop_imgs)} VOC07 photos with H,W >= 336", flush=True)

    dy_p, dx_p = 3, 5  # 48px, 80px shift
    # Overlapping grid in crop A: r in [dy_p..15], c in [dx_p..15] -> matches (r-dy_p, c-dx_p) in crop B
    ov_A_r, ov_A_c = np.meshgrid(np.arange(dy_p, 16), np.arange(dx_p, 16), indexing="ij")
    ov_A_idx = (ov_A_r * 16 + ov_A_c).reshape(-1)
    ov_B_r, ov_B_c = ov_A_r - dy_p, ov_A_c - dx_p
    ov_B_idx = (ov_B_r * 16 + ov_B_c).reshape(-1)
    # Interior mask: >= 2 patches from edge in BOTH crops
    is_interior = (
        (ov_A_r >= 2) & (ov_A_r <= 13) & (ov_A_c >= 2) & (ov_A_c <= 13) &
        (ov_B_r >= 2) & (ov_B_r <= 13) & (ov_B_c >= 2) & (ov_B_c <= 13)
    ).reshape(-1)

    state["grid_hw"] = (16, 16)
    u2_arms = ["raw_k", "psc_k", "prefix_k", "both_k", "raw_o", "psc_o", "prefix_o", "both_o"]
    u2_metrics = {a: {"cos_all": [], "nn_all": [], "nn_int": [], "nn_bdr": [], "pos_false": [], "err_all": []} for a in u2_arms}

    for i, (img_id, arr) in enumerate(crop_imgs):
        H, W, _ = arr.shape
        r0 = (H - 256 - dy_p * 16) // 2
        c0 = (W - 256 - dx_p * 16) // 2
        xA = to_tensor(arr[r0:r0 + 256, c0:c0 + 256])
        xB = to_tensor(arr[r0 + dy_p * 16:r0 + dy_p * 16 + 256, c0 + dx_p * 16:c0 + dx_p * 16 + 256])
        batch = torch.cat([xA, xB], dim=0)

        arm_feats = {}
        for tag, tor, p2p, pr2p in [("raw", False, False, False), ("prefix", False, True, True), ("both", True, True, True)]:
            set_arm(state, n_layers, tor, p2p, pr2p)
            with torch.no_grad():
                fo = model.forward_features(batch)[:, npt:, :].numpy()
            fk = state["last_k_pre"]
            arm_feats[f"{tag}_k"] = (fk[0], fk[1])
            arm_feats[f"{tag}_o"] = (fo[0], fo[1])
        arm_feats["psc_k"] = (apply_psc(arm_feats["raw_k"][0], Vs_k16, al_k16), apply_psc(arm_feats["raw_k"][1], Vs_k16, al_k16))
        arm_feats["psc_o"] = (apply_psc(arm_feats["raw_o"][0], Vs_o, al_o), apply_psc(arm_feats["raw_o"][1], Vs_o, al_o))

        for a, (FA, FB) in arm_feats.items():
            FAn = FA / np.maximum(np.linalg.norm(FA, axis=1, keepdims=True), 1e-12)
            FBn = FB / np.maximum(np.linalg.norm(FB, axis=1, keepdims=True), 1e-12)
            sim = FAn[ov_A_idx] @ FBn.T  # (M, 256)
            true_cos = sim[np.arange(len(ov_A_idx)), ov_B_idx]
            nn_pred = np.argmax(sim, axis=1)
            correct = (nn_pred == ov_B_idx)
            # Positional false match: wrong match landing at SAME absolute grid index ov_A_idx
            wrong = ~correct
            pos_false = float(np.mean(nn_pred[wrong] == ov_A_idx[wrong])) if np.any(wrong) else 0.0
            pred_r, pred_c = np.divmod(nn_pred, 16)
            true_r, true_c = ov_B_r.reshape(-1), ov_B_c.reshape(-1)
            dist = np.sqrt((pred_r - true_r)**2 + (pred_c - true_c)**2)

            u2_metrics[a]["cos_all"].append(float(np.mean(true_cos)))
            u2_metrics[a]["nn_all"].append(float(np.mean(correct)))
            u2_metrics[a]["nn_int"].append(float(np.mean(correct[is_interior])))
            u2_metrics[a]["nn_bdr"].append(float(np.mean(correct[~is_interior])))
            u2_metrics[a]["pos_false"].append(pos_false)
            u2_metrics[a]["err_all"].append(float(np.mean(dist)))

    u2_summary = {}
    for a in u2_arms:
        d = {k: round(100.0 * float(np.mean(v)) if k in ("nn_all", "nn_int", "nn_bdr", "pos_false") else float(np.mean(v)), 3) for k, v in u2_metrics[a].items()}
        u2_summary[a] = d
        print(
            f"  {a:9s} | cos={d['cos_all']:.3f} | NN_all={d['nn_all']:5.2f}% (int={d['nn_int']:5.2f}%, bdr={d['nn_bdr']:5.2f}%) | "
            f"pos_false={d['pos_false']:5.2f}% (chance 0.39%) | err={d['err_all']:.2f}p",
            flush=True,
        )
    # Paired CIs for Both vs PSC and Prefix vs PSC on keys & outputs
    u2_cis = {
        "both_k_vs_psc_k_nn_int": paired_bootstrap_ci(u2_metrics["both_k"]["nn_int"], u2_metrics["psc_k"]["nn_int"]),
        "prefix_k_vs_psc_k_nn_int": paired_bootstrap_ci(u2_metrics["prefix_k"]["nn_int"], u2_metrics["psc_k"]["nn_int"]),
        "both_o_vs_psc_o_nn_int": paired_bootstrap_ci(u2_metrics["both_o"]["nn_int"], u2_metrics["psc_o"]["nn_int"]),
        "both_o_vs_psc_o_pos_false": paired_bootstrap_ci(u2_metrics["both_o"]["pos_false"], u2_metrics["psc_o"]["pos_false"]),
        "both_k_vs_psc_k_pos_false": paired_bootstrap_ci(u2_metrics["both_k"]["pos_false"], u2_metrics["psc_k"]["pos_false"]),
    }
    results["U2_noncyclic_crop"] = {"summary": u2_summary, "paired_cis": u2_cis}

    # =========================================================================
    # U3: Cross-Image Positional False Matches (150 pairs, normal & rot180 B)
    # =========================================================================
    print("\n=== U3: Cross-Image Positional False Matches (120 unrelated pairs, normal & rot180) ===", flush=True)
    # Pre-extract 120 resized 256x256 images and their 180-deg rotations
    xs_norm, xs_rot = [], []
    for img_id, img_path, _ in all_voc[:120]:
        pil = Image.open(img_path).convert("RGB").resize((256, 256), Image.BILINEAR)
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        xs_norm.append(to_tensor(arr))
        xs_rot.append(to_tensor(arr[::-1, ::-1].copy()))
    X_norm = torch.cat(xs_norm, dim=0)
    X_rot = torch.cat(xs_rot, dim=0)

    state["grid_hw"] = (16, 16)
    u3_res = {}
    q_r, q_c = np.divmod(np.arange(256), 16)
    for tag, tor, p2p, pr2p in [("raw", False, False, False), ("prefix", False, True, True), ("both", True, True, True)]:
        set_arm(state, n_layers, tor, p2p, pr2p)
        with torch.no_grad():
            fo_n = model.forward_features(X_norm)[:, npt:, :].numpy()
            fk_n = state["last_k_pre"].copy()
            fo_r = model.forward_features(X_rot)[:, npt:, :].numpy()
            fk_r = state["last_k_pre"].copy()

        sub_arms = [(f"{tag}_k", fk_n, fk_r), (f"{tag}_o", fo_n, fo_r)]
        if tag == "raw":
            fk_n_p = np.stack([apply_psc(fk_n[i], Vs_k16, al_k16) for i in range(120)])
            fk_r_p = np.stack([apply_psc(fk_r[i], Vs_k16, al_k16) for i in range(120)])
            fo_n_p = np.stack([apply_psc(fo_n[i], Vs_o, al_o) for i in range(120)])
            fo_r_p = np.stack([apply_psc(fo_r[i], Vs_o, al_o) for i in range(120)])
            sub_arms += [("psc_k", fk_n_p, fk_r_p), ("psc_o", fo_n_p, fo_r_p)]

        for a_name, Fn, Fr in sub_arms:
            Fn_u = Fn / np.maximum(np.linalg.norm(Fn, axis=2, keepdims=True), 1e-12)
            Fr_u = Fr / np.maximum(np.linalg.norm(Fr, axis=2, keepdims=True), 1e-12)
            out_d = {}
            for cond_label, B_pool in [("normal", Fn_u), ("rot180", Fr_u)]:
                near1, corr_r, corr_c = [], [], []
                for i in range(120):
                    j = (i + 60) % 120
                    nn = np.argmax(Fn_u[i] @ B_pool[j].T, axis=1)
                    mr, mc = np.divmod(nn, 16)
                    near1.append(float(np.mean((np.abs(mr - q_r) <= 1) & (np.abs(mc - q_c) <= 1))))
                    corr_r.append(float(np.corrcoef(q_r, mr)[0, 1]) if np.std(mr) > 1e-6 else 0.0)
                    corr_c.append(float(np.corrcoef(q_c, mc)[0, 1]) if np.std(mc) > 1e-6 else 0.0)
                out_d[cond_label] = {
                    "near1_pct": round(100.0 * float(np.mean(near1)), 2),
                    "coord_corr_mean": round(0.5 * (float(np.mean(corr_r)) + float(np.mean(corr_c))), 3),
                }
            u3_res[a_name] = out_d
            print(
                f"  {a_name:9s} | normal: near1={out_d['normal']['near1_pct']:5.2f}% (r={out_d['normal']['coord_corr_mean']:+.3f}) | "
                f"rot180: near1={out_d['rot180']['near1_pct']:5.2f}% (r={out_d['rot180']['coord_corr_mean']:+.3f}) [chance=3.52%, r=0]",
                flush=True,
            )
    results["U3_cross_image_false_matches"] = u3_res

    # =========================================================================
    # U4: Diagnose TokenCut 12.4pp gap (border vs interior GT boxes, Raw-PSC on Both)
    # =========================================================================
    print("\n=== U4: TokenCut Gap Diagnosis (N=100 VOC07, border vs interior GT + cross-PSC) ===", flush=True)
    voc100 = load_voc07_trainval(limit=100, seed=0)
    u4_hits = {k: [] for k in ["raw", "raw+psc", "both", "both+rawpsc", "prefix"]}
    gt_touches_border = []
    for img_id, img_path, gt_boxes in voc100:
        x_img, ghw = preprocess_native(img_path, 16)
        H_px, W_px = ghw[0] * 16, ghw[1] * 16
        # Does ANY GT box touch within 16px of image border?
        touches = bool(np.any((gt_boxes[:, 0] <= 16) | (gt_boxes[:, 1] <= 16) | (gt_boxes[:, 2] >= W_px - 16) | (gt_boxes[:, 3] >= H_px - 16)))
        gt_touches_border.append(touches)
        state["grid_hw"] = ghw

        set_arm(state, n_layers, False, False, False)
        with torch.no_grad(): model.forward_features(x_img)
        kr = state["last_k_pre"][0]
        set_arm(state, n_layers, False, True, True)
        with torch.no_grad(): model.forward_features(x_img)
        kp = state["last_k_pre"][0]
        set_arm(state, n_layers, True, True, True)
        with torch.no_grad(): model.forward_features(x_img)
        kb = state["last_k_pre"][0]

        for name, F_m, tau_use in [
            ("raw", kr, 0.8),
            ("raw+psc", apply_psc(kr, Vs_k16, al_k16), 0.6),
            ("both", kb, 0.8),
            ("both+rawpsc", apply_psc(kb, Vs_k16, al_k16), 0.6),
            ("prefix", kp, 0.7),
        ]:
            box = official_tokencut_bbox(F_m, ghw, 16, tau=tau_use, corner_check=True)
            u4_hits[name].append(1 if max_iou(box, gt_boxes) >= 0.5 else 0)

    gt_b = np.array(gt_touches_border)
    u4_res = {"n_border_gt": int(gt_b.sum()), "n_interior_gt": int((~gt_b).sum())}
    for k, h in u4_hits.items():
        ha = np.array(h)
        u4_res[k] = {
            "all": round(100.0 * float(ha.mean()), 1),
            "border_gt": round(100.0 * float(ha[gt_b].mean()), 1) if gt_b.any() else None,
            "interior_gt": round(100.0 * float(ha[~gt_b].mean()), 1) if (~gt_b).any() else None,
        }
        print(f"  {k:12s} | all={u4_res[k]['all']:5.1f}% | border_GT(n={int(gt_b.sum())})={u4_res[k]['border_gt']:5.1f}% | interior_GT(n={int((~gt_b).sum())})={u4_res[k]['interior_gt']:5.1f}%", flush=True)
    results["U4_tokencut_diag"] = u4_res

    # =========================================================================
    # U5: Circuit Audit Controls (C2 per-image cyclic shift equivariance + C3 layer energy)
    # =========================================================================
    print("\n=== U5A: C2 Per-Image Cyclic Shift Error (Noise vs Real Photos) ===", flush=True)
    state["grid_hw"] = (16, 16)
    torch.manual_seed(7)
    x_noise4 = torch.randn(4, 3, 256, 256)
    x_photo4 = X_norm[:4]
    u5a = {}
    for cond_name, tor, p2p, pr2p in [
        ("tor_neither", True, False, False),
        ("tor_p2pref_only", True, True, False),
        ("tor_pref2p_only", True, False, True),
        ("tor_both", True, True, True),
    ]:
        set_arm(state, n_layers, tor, p2p, pr2p)
        d = {}
        for dom, X_in in [("noise", x_noise4), ("photo", x_photo4)]:
            X_sh = torch.roll(X_in, shifts=(3 * 16, 5 * 16), dims=(2, 3))
            with torch.no_grad():
                f1 = model.forward_features(X_in)[:, npt:, :].reshape(-1, 16, 16, 384)
                f2 = model.forward_features(X_sh)[:, npt:, :].reshape(-1, 16, 16, 384)
            f1_sh = torch.roll(f1, shifts=(3, 5), dims=(1, 2))
            rel_err = float((f2 - f1_sh).norm() / f1_sh.norm() * 100.0)
            d[dom] = round(rel_err, 5)
        u5a[cond_name] = d
        print(f"  {cond_name:16s} | noise shift err={d['noise']:8.4f}% | photo shift err={d['photo']:8.4f}%", flush=True)
    results["U5A_c2_per_image_shift"] = u5a

    print("\n=== U5B: C3 Layer-by-Layer Unnormalized Template Energy ||T_l||^2 (32 noise imgs) ===", flush=True)
    u5b = {}
    for cfg_name, fix_set in [
        ("standard_all", set()),
        ("early_seed_only_L0_L3_std", set(range(4, 12))),
        ("late_only_L10_L11_std", set(range(0, 10))),
    ]:
        state["tor_layers"] = [l in fix_set for l in range(n_layers)]
        state["p2pref_layers"] = [l in fix_set for l in range(n_layers)]
        state["pref2p_layers"] = [l in fix_set for l in range(n_layers)]
        state["capture_layers"] = True
        state["layer_outs"] = []
        with torch.no_grad():
            model.forward_features(noise32)
        state["capture_layers"] = False
        energies, eq4s = [], []
        for lo in state["layer_outs"]:
            R = lo - lo.mean(axis=1, keepdims=True)
            T = R.mean(axis=0)
            energies.append(round(float(np.mean(np.sum(T**2, axis=-1))), 3))
            T1, T2 = R[:16].mean(axis=0), R[16:].mean(axis=0)
            eq4s.append(round(float(np.sum(T1 * T2) / max(np.sqrt(np.sum(T1**2) * np.sum(T2**2)), 1e-12)), 3))
        u5b[cfg_name] = {"tmpl_energy_by_layer": energies, "eq4_by_layer": eq4s}
        print(f"  {cfg_name:26s} | E_tmpl: {energies}", flush=True)
        print(f"  {'':26s} | Eq4   : {eq4s}", flush=True)
    results["U5B_c3_layer_energy"] = u5b

    out_path = "/home/ubuntu/repos/dinov3-interp/results/ultra_cpu_suite/results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL U1-U5 DONE in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
