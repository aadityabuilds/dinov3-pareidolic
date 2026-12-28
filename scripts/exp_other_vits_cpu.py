"""
Cross-architecture CPU benchmark: test white-noise pareidolia (Lin et al. Eq. 4),
single-image Moran's I z-score, and our zero-weight 2x2 RoPE intervention
(Toroidal 2D RoPE + Bidirectional Prefix Un-Rotation) across non-DINOv3 ViTs.
"""
import json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import timm
from timm.layers.pos_embed_sincos import apply_rot_embed_cat

torch.set_num_threads(min(8, os.cpu_count() or 4))

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(BASE, "results", "other_vits_cpu.json")


def lin_eq4(feats: torch.Tensor) -> float:
    """Split-half normalized repeatability (Lin et al. Eq. 4) on (N, P, D)."""
    N = feats.shape[0]
    h = N // 2
    A, B = feats[:h], feats[h:2 * h]
    # Center per-image across patches
    A = A - A.mean(dim=1, keepdim=True)
    B = B - B.mean(dim=1, keepdim=True)
    mA, mB = A.mean(dim=0), B.mean(dim=0)
    num = float((mA * mB).sum().item())
    den = math.sqrt(float((A ** 2).sum(dim=(1, 2)).mean().item()) * float((B ** 2).sum(dim=(1, 2)).mean().item())) + 1e-12
    return num / den


def moran_i_z(grid_2d: np.ndarray) -> float:
    """Rook-adjacency Moran's I z-score on a 2D (H, W) array."""
    H, W = grid_2d.shape
    x = grid_2d.astype(np.float64) - grid_2d.mean()
    denom = float((x * x).sum())
    if denom < 1e-12:
        return 0.0
    num = float((x[:-1, :] * x[1:, :]).sum() + (x[:, :-1] * x[:, 1:]).sum()) * 2.0
    S0 = 2.0 * (H * (W - 1) + W * (H - 1))
    n = H * W
    I = (n / S0) * (num / denom)
    EI = -1.0 / (n - 1)
    # Approximate randomization variance under rook grid
    varI = (2.0 / S0) * (n * n / ((n - 1) * (n + 1)))
    return float((I - EI) / math.sqrt(max(varI, 1e-12)))


def single_image_pc1_moran(feats: torch.Tensor, H: int, W: int) -> float:
    """Mean single-image PC1 Moran's I z-score across (N, H*W, D)."""
    zs = []
    for i in range(feats.shape[0]):
        X = feats[i] - feats[i].mean(dim=0, keepdim=True)
        _, _, Vh = torch.linalg.svd(X, full_matrices=False)
        pc1 = (X @ Vh[0]).reshape(H, W).numpy()
        zs.append(moran_i_z(pc1))
    return float(np.mean(zs))


def make_toroidal_rope(rope_cat: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """
    Universal toroidal snap for timm RotaryEmbeddingCat tensor of shape (H*W, 2*dim) = [sin, cos].
    Snaps each channel's (dy, dx) angular step to exact integer cycles (2*pi*ky/H, 2*pi*kx/W).
    """
    dim = rope_cat.shape[-1] // 2
    sin_e, cos_e = rope_cat[:, :dim], rope_cat[:, dim:]
    theta = torch.atan2(sin_e, cos_e).reshape(H, W, dim)

    def wrap_diff(a, b):
        d = a - b
        return (d + math.pi) % (2 * math.pi) - math.pi

    dy = wrap_diff(theta[1, 0], theta[0, 0])
    dx = wrap_diff(theta[0, 1], theta[0, 0])
    ky = torch.round(dy * H / (2 * math.pi))
    kx = torch.round(dx * W / (2 * math.pi))

    ys = torch.arange(H, device=rope_cat.device, dtype=rope_cat.dtype)[:, None, None]
    xs = torch.arange(W, device=rope_cat.device, dtype=rope_cat.dtype)[None, :, None]
    th_tor = (2 * math.pi * ky / H) * ys + (2 * math.pi * kx / W) * xs
    th_tor = th_tor.reshape(H * W, dim)
    return torch.cat([torch.sin(th_tor), torch.cos(th_tor)], dim=-1).to(rope_cat.dtype)


def patch_timm_rope_attention(model, state):
    """Monkey-patch all attention modules in a timm RoPE ViT to support 2x2 switches."""
    for blk in model.blocks:
        attn = blk.attn
        orig_forward = attn.forward

        def make_fwd(a_mod):
            def fwd(x, rope=None, attn_mask=None, is_causal=False):
                B, N, C = x.shape
                gate = a_mod.gate(x).sigmoid() if getattr(a_mod, "gate", None) is not None else None
                if a_mod.qkv is not None:
                    if getattr(a_mod, "q_bias", None) is None:
                        qkv = a_mod.qkv(x)
                    else:
                        qkv_bias = torch.cat((a_mod.q_bias, a_mod.k_bias, a_mod.v_bias))
                        if getattr(a_mod, "qkv_bias_separate", False):
                            qkv = a_mod.qkv(x) + qkv_bias
                        else:
                            qkv = F.linear(x, weight=a_mod.qkv.weight, bias=qkv_bias)
                    qkv = qkv.reshape(B, N, 3, a_mod.num_heads, -1).permute(2, 0, 3, 1, 4)
                    q, k, v = qkv.unbind(0)
                else:
                    q = a_mod.q_proj(x).reshape(B, N, a_mod.num_heads, -1).transpose(1, 2)
                    k = a_mod.k_proj(x).reshape(B, N, getattr(a_mod, "num_kv_heads", a_mod.num_heads), -1).transpose(1, 2)
                    v = a_mod.v_proj(x).reshape(B, N, getattr(a_mod, "num_kv_heads", a_mod.num_heads), -1).transpose(1, 2)

                q, k = a_mod.q_norm(q), a_mod.k_norm(k)
                q_raw, k_raw = q, k
                npt = a_mod.num_prefix_tokens

                if rope is not None:
                    r_use = state["tor_rope"] if state["toroidal"] else rope
                    half = getattr(a_mod, "rotate_half", False)
                    q = torch.cat([q[:, :, :npt, :], apply_rot_embed_cat(q[:, :, npt:, :], r_use, half=half)], dim=2).type_as(v)
                    k = torch.cat([k[:, :, :npt, :], apply_rot_embed_cat(k[:, :, npt:, :], r_use, half=half)], dim=2).type_as(v)

                if getattr(a_mod, "num_kv_groups", 1) > 1:
                    k = k.repeat_interleave(a_mod.num_kv_groups, dim=1)
                    k_raw = k_raw.repeat_interleave(a_mod.num_kv_groups, dim=1)
                    v = v.repeat_interleave(a_mod.num_kv_groups, dim=1)

                logits = (q * a_mod.scale) @ k.transpose(-2, -1)
                if state["unrot_prefix"] and npt > 0:
                    logits[:, :, npt:, :npt] = (q_raw[:, :, npt:, :] * a_mod.scale) @ k_raw[:, :, :npt, :].transpose(-2, -1)
                    logits[:, :, :npt, npt:] = (q_raw[:, :, :npt, :] * a_mod.scale) @ k_raw[:, :, npt:, :].transpose(-2, -1)

                attn_w = logits.softmax(dim=-1)
                out = (attn_w @ v).transpose(1, 2).reshape(B, N, -1)
                out = a_mod.norm(out)
                if gate is not None:
                    out = out * gate
                out = a_mod.proj(out)
                return out
            return fwd

        attn.forward = make_fwd(attn)


@torch.no_grad()
def eval_model(model_name: str, zero_pos_embed: bool = False, n_noise: int = 16):
    t0 = time.time()
    print(f"\n>>> Loading {model_name} (zero_pos_embed={zero_pos_embed})...", flush=True)
    model = timm.create_model(model_name, pretrained=True).eval()
    img_size = model.patch_embed.img_size
    H_px, W_px = (img_size, img_size) if isinstance(img_size, int) else img_size
    patch_size = model.patch_embed.patch_size
    pH, pW = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
    H, W = H_px // pH, W_px // pW
    npt = getattr(model, "num_prefix_tokens", 0)
    has_rope = getattr(model, "rope", None) is not None
    has_ape = getattr(model, "pos_embed", None) is not None

    if zero_pos_embed and has_ape:
        model.pos_embed.data.zero_()

    g = torch.Generator().manual_seed(42)
    noise = torch.randn(n_noise, 3, H_px, W_px, generator=g)

    def get_patches(x):
        feats = model.forward_features(x)
        return feats[:, npt:, :]

    # Native reference check
    ref_out = get_patches(noise[:2])

    res = {
        "model": model_name,
        "img_size": [H_px, W_px],
        "grid": [H, W],
        "num_prefix_tokens": npt,
        "has_rope": has_rope,
        "has_pos_embed": has_ape,
        "zeroed_pos_embed": zero_pos_embed,
        "arms": {},
    }

    if not has_rope:
        feats = get_patches(noise)
        res["arms"]["standard"] = {
            "lin_eq4": round(lin_eq4(feats), 5),
            "single_img_pc1_moran_z": round(single_image_pc1_moran(feats, H, W), 3),
        }
        print(f"  [no-RoPE] std Eq.4={res['arms']['standard']['lin_eq4']:.4f}, Moran z={res['arms']['standard']['single_img_pc1_moran_z']:.2f} ({time.time()-t0:.1f}s)", flush=True)
        return res

    raw_rope = model.rope.get_embed()
    tor_rope = make_toroidal_rope(raw_rope, H, W)
    state = {"toroidal": False, "unrot_prefix": False, "tor_rope": tor_rope}
    patch_timm_rope_attention(model, state)

    # Parity check
    parity_out = get_patches(noise[:2])
    parity_err = float((ref_out - parity_out).abs().max().item())
    res["parity_max_abs_diff"] = parity_err

    arms = [
        ("standard", False, False),
        ("prefix_only", False, True),
        ("toroidal_only", True, False),
        ("both_fixed", True, True),
    ]
    # Cyclic (3, 5)-patch shift test image
    img0 = noise[:1]
    img_shifted = torch.roll(img0, shifts=(3 * pH, 5 * pW), dims=(2, 3))

    for arm_name, tor, unrot in arms:
        state["toroidal"] = tor
        state["unrot_prefix"] = unrot
        feats = get_patches(noise)
        eq4 = lin_eq4(feats)
        mz = single_image_pc1_moran(feats, H, W)

        f0 = get_patches(img0).reshape(1, H, W, -1)
        f1 = get_patches(img_shifted).reshape(1, H, W, -1)
        f0_roll = torch.roll(f0, shifts=(3, 5), dims=(1, 2))
        shift_err_pct = float(((f1 - f0_roll).norm() / (f0_roll.norm() + 1e-12)).item() * 100.0)

        res["arms"][arm_name] = {
            "lin_eq4": round(eq4, 5),
            "single_img_pc1_moran_z": round(mz, 3),
            "shift_3_5_err_pct": round(shift_err_pct, 5),
        }
        print(f"  {arm_name:14s}: Eq.4={eq4:+.4f}  Moran_z={mz:6.2f}  shift_err={shift_err_pct:.4f}%", flush=True)

    print(f"  Done in {time.time()-t0:.1f}s (parity max diff={parity_err:.2e})", flush=True)
    return res


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    runs = [
        ("vit_base_patch16_rope_224.naver_in1k", False),
        ("vit_betwixt_patch16_rope_reg4_gap_256.sbb_in1k", False),
        ("eva02_base_patch14_224.mim_in22k", False),
        ("eva02_base_patch14_224.mim_in22k", True),
        ("eva02_base_patch16_clip_224.merged2b", False),
        ("eva02_base_patch16_clip_224.merged2b", True),
        ("vit_base_patch16_siglip_224.v2_webli", False),
    ]
    all_res = {}
    for name, zpe in runs:
        key = f"{name}__zero_ape" if zpe else name
        all_res[key] = eval_model(name, zero_pos_embed=zpe, n_noise=16)
        with open(OUT_PATH, "w") as f:
            json.dump(all_res, f, indent=2)
    print(f"\nSaved all cross-architecture results to {OUT_PATH}")


if __name__ == "__main__":
    main()
