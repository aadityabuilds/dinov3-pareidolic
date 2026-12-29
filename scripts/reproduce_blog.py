"""Self-contained reproduction of all DINOv3 ViT-B/16 blog numbers and controls.

Reproduces:
  1. Appendix A: Layer 0 shared query baseline (patch_embed, blocks[0].norm1, Layer 0 queries).
  2. Appendix B: Constant-Q/K boundary softmax test (ordinary vs. wrapped boundaries).
  3. Main + Appendix C: Baseline, special-token fix, toroidal (rounded-frequency) fix,
     both original fixes, frequency-preserving wrapped-displacement fix, and
     frequency-preserving wrapped-displacement + special-token fix across 6 noise seeds.
  4. Circular-shift equivariance check for PC 3 under both fixes.

Usage:
  python3 scripts/reproduce_blog.py
"""

import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import timm
from timm.layers.pos_embed_sincos import apply_rot_embed_cat


def adapted_repeatability_eq4(feats: np.ndarray) -> float:
    """Split-half normalized repeatability adapted from Lin et al. (2026) Eq. 4.

    feats: (N, P, D) array of patch embeddings across N independent noise seeds.
    """
    assert feats.shape[0] % 2 == 0
    # Center each image across patches (spatial variation per seed)
    centered = feats - feats.mean(axis=1, keepdims=True)
    half = centered.shape[0] // 2
    m1 = centered[:half].mean(axis=0)
    m2 = centered[half:].mean(axis=0)
    num = float(np.sum(m1 * m2))
    den = float(np.mean(np.sum(centered ** 2, axis=(1, 2))))
    return num / (den + 1e-12)


def pca_top3(patch_feats: np.ndarray):
    """Return top-3 PCA spatial maps (3, P) and explained variance ratios (3,)."""
    x = patch_feats - patch_feats.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    var = (s ** 2) / np.sum(s ** 2)
    return (u[:, :3] * s[:3]).T, var[:3]


def mean_pairwise_abs_corr(maps: list[np.ndarray]) -> float:
    vals = []
    for i in range(len(maps)):
        a = maps[i] - maps[i].mean()
        for j in range(i + 1, len(maps)):
            b = maps[j] - maps[j].mean()
            r = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            vals.append(abs(r))
    return float(np.mean(vals))


def build_displacement_tables(H: int, W: int, periods: torch.Tensor, wrap: bool):
    """Build exact (H, H, M) and (W, W, M) cos/sin tables for relative displacements."""
    # DINOv3 centered normalized coords in [-1, 1] with span 2
    ys = (torch.arange(H, dtype=torch.float32) + 0.5) / H * 2.0 - 1.0
    xs = (torch.arange(W, dtype=torch.float32) + 0.5) / W * 2.0 - 1.0
    dy = ys[None, :] - ys[:, None]  # (H, H): y_j - y_i
    dx = xs[None, :] - xs[:, None]  # (W, W): x_j - x_i
    if wrap:
        dy = torch.remainder(dy + 1.0, 2.0) - 1.0
        dx = torch.remainder(dx + 1.0, 2.0) - 1.0
    p = periods.detach().cpu().float()
    ang_y = 2.0 * math.pi * dy[:, :, None] / p[None, None, :]  # (H, H, 16)
    ang_x = 2.0 * math.pi * dx[:, :, None] / p[None, None, :]  # (W, W, 16)
    return (
        torch.cos(ang_y),
        torch.sin(ang_y),
        torch.cos(ang_x),
        torch.sin(ang_x),
    )


def build_toroidal_rounded_rope(model, H: int, W: int):
    """Original frequency-rounded toroidal RoPE embedding (rounds 2/periods to integers)."""
    rope = model.rope
    periods = rope.periods.detach().clone()
    cycles = torch.round(2.0 / periods)
    # angles = 2*pi * coord * (cycles / 2) = pi * cycles * coord
    ys = (torch.arange(H, dtype=periods.dtype) + 0.5) / H * 2.0 - 1.0
    xs = (torch.arange(W, dtype=periods.dtype) + 0.5) / W * 2.0 - 1.0
    yy, xx = torch.meshgrid(ys, xs, indexing=rope.grid_indexing)
    coords = torch.stack([yy, xx], dim=-1).reshape(-1, 2)  # (HW, 2)
    angles = math.pi * coords[:, :, None] * cycles[None, None, :]  # (HW, 2, 16)
    angles = angles.flatten(1)  # (HW, 32)
    if rope.rotate_half:
        sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
        cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
    else:
        sin = angles.sin().repeat_interleave(2, dim=-1)
        cos = angles.cos().repeat_interleave(2, dim=-1)
    return torch.cat([sin, cos], dim=-1), cycles.int().tolist()


def patch_to_patch_rel_logits(q_p, k_p, cos_y, sin_y, cos_x, sin_x, H, W, rotate_half: bool):
    """Compute exact q_i^T R(theta_j - theta_i) k_j for all patch pairs (i, j)."""
    # q_p, k_p: (nh, HW, D)
    nh, _, D = q_p.shape
    M = D // 4  # 16
    if rotate_half:
        # Layout: [y_0..y_{M-1}, x_0..x_{M-1}, y_0..y_{M-1}, x_0..x_{M-1}]
        qa = q_p[:, :, : 2 * M].reshape(nh, H, W, 2, M)
        qb = q_p[:, :, 2 * M :].reshape(nh, H, W, 2, M)
        ka = k_p[:, :, : 2 * M].reshape(nh, H, W, 2, M)
        kb = k_p[:, :, 2 * M :].reshape(nh, H, W, 2, M)
        qay, qax = qa[:, :, :, 0, :], qa[:, :, :, 1, :]
        qby, qbx = qb[:, :, :, 0, :], qb[:, :, :, 1, :]
        kay, kax = ka[:, :, :, 0, :], ka[:, :, :, 1, :]
        kby, kbx = kb[:, :, :, 0, :], kb[:, :, :, 1, :]
    else:
        # Interleaved pairs: [y0a, y0b, y1a, y1b, ..., x0a, x0b, ...]
        qp = q_p.reshape(nh, H, W, 2, M, 2)
        kp = k_p.reshape(nh, H, W, 2, M, 2)
        qay, qby = qp[:, :, :, 0, :, 0], qp[:, :, :, 0, :, 1]
        qax, qbx = qp[:, :, :, 1, :, 0], qp[:, :, :, 1, :, 1]
        kay, kby = kp[:, :, :, 0, :, 0], kp[:, :, :, 0, :, 1]
        kax, kbx = kp[:, :, :, 1, :, 0], kp[:, :, :, 1, :, 1]

    # y contribution: (qay*kay + qby*kby)*cos_y + (qby*kay - qay*kby)*sin_y
    # Wait: check sign! apply_rot_embed does:
    #   R(theta)[a, b] = [a cos - b sin, b cos + a sin]
    # So (R(ti) q)^T (R(tj) k) = q^T R(tj - ti) k
    #   = qa*(ka cos(dt) - kb sin(dt)) + qb*(kb cos(dt) + ka sin(dt))
    #   = (qa*ka + qb*kb) cos(dt) + (qb*ka - qa*kb) sin(dt)
    # Factor via intermediate projections along H/W for speed:
    # y: sum_m [ (qay * cos_y + qby * sin_y) * kay + (qby * cos_y - qay * sin_y) * kby ]
    # Memory: 12*32*32*32*16*4 = 25 MB, takes ~20ms on CPU!
    ay = torch.einsum("hyxm,yYm->hyxYm", qay, cos_y) + torch.einsum("hyxm,yYm->hyxYm", qby, sin_y)
    by = torch.einsum("hyxm,yYm->hyxYm", qby, cos_y) - torch.einsum("hyxm,yYm->hyxYm", qay, sin_y)
    logits_y = torch.einsum("hyxYm,hYXm->hyxYX", ay, kay) + torch.einsum("hyxYm,hYXm->hyxYX", by, kby)

    ax = torch.einsum("hyxm,xXm->hyxXm", qax, cos_x) + torch.einsum("hyxm,xXm->hyxXm", qbx, sin_x)
    bx = torch.einsum("hyxm,xXm->hyxXm", qbx, cos_x) - torch.einsum("hyxm,xXm->hyxXm", qax, sin_x)
    logits_x = torch.einsum("hyxXm,hYXm->hyxYX", ax, kax) + torch.einsum("hyxXm,hYXm->hyxYX", bx, kbx)

    return (logits_y + logits_x).reshape(nh, H * W, H * W)


def forward_with_intervention(
    model,
    x: torch.Tensor,
    fix_special: bool = False,
    border_mode: str = "none",  # "none" | "toroidal_rounded" | "wrapped_exact"
    toroidal_rope=None,
    wrap_tables=None,
):
    """Run DINOv3 ViT-B/16 forward pass and return final patch tokens (HW, C)."""
    H = W = x.shape[-1] // 16
    npt = model.num_prefix_tokens
    tokens = model.patch_embed(x)
    tokens, orig_rope = model._pos_embed(tokens)
    tokens = model.norm_pre(tokens)

    rope_for_patches = toroidal_rope if border_mode == "toroidal_rounded" else orig_rope

    for blk in model.blocks:
        attn = blk.attn
        normed = blk.norm1(tokens)
        B, N, C = normed.shape
        qkv = attn.qkv(normed).reshape(B, N, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # (1, nh, N, D)
        q, k = attn.q_norm(q), attn.k_norm(k)
        half = getattr(attn, "rotate_half", False)

        # Build full (nh, N, N) logits
        q_raw = q[0]
        k_raw = k[0]
        q_rot_p = apply_rot_embed_cat(q_raw[:, npt:], rope_for_patches, half=half).type_as(v)
        k_rot_p = apply_rot_embed_cat(k_raw[:, npt:], rope_for_patches, half=half).type_as(v)

        logits = torch.empty((attn.num_heads, N, N), dtype=q_raw.dtype, device=q_raw.device)
        # special -> special
        logits[:, :npt, :npt] = q_raw[:, :npt] @ k_raw[:, :npt].transpose(-2, -1)
        # patch <-> special
        if fix_special:
            logits[:, npt:, :npt] = q_raw[:, npt:] @ k_raw[:, :npt].transpose(-2, -1)
            logits[:, :npt, npt:] = q_raw[:, :npt] @ k_raw[:, npt:].transpose(-2, -1)
        else:
            logits[:, npt:, :npt] = q_rot_p @ k_raw[:, :npt].transpose(-2, -1)
            logits[:, :npt, npt:] = q_raw[:, :npt] @ k_rot_p.transpose(-2, -1)

        # patch -> patch
        if border_mode == "wrapped_exact":
            cos_y, sin_y, cos_x, sin_x = wrap_tables
            logits[:, npt:, npt:] = patch_to_patch_rel_logits(
                q_raw[:, npt:], k_raw[:, npt:], cos_y, sin_y, cos_x, sin_x, H, W, half
            )
        else:
            logits[:, npt:, npt:] = q_rot_p @ k_rot_p.transpose(-2, -1)

        probs = (logits * attn.scale).softmax(dim=-1)
        out = (probs @ v[0]).transpose(0, 1).reshape(1, N, C)
        out = attn.norm(out)
        out = attn.proj(out)

        if blk.gamma_1 is not None:
            out = blk.gamma_1 * out
        tokens = tokens + out
        x_mlp = blk.mlp(blk.norm2(tokens))
        if blk.gamma_2 is not None:
            x_mlp = blk.gamma_2 * x_mlp
        tokens = tokens + x_mlp

    tokens = model.norm(tokens)
    return tokens[0, npt:].detach().cpu().numpy()


def main():
    t0 = time.time()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    model = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=True).eval()
    H = W = 32
    npt = model.num_prefix_tokens
    half = getattr(model.blocks[0].attn, "rotate_half", False)

    # Sanity-check our unwrapped exact displacement math against timm's baseline
    unwrapped_tables = build_displacement_tables(H, W, model.rope.periods, wrap=False)
    wrapped_tables = build_displacement_tables(H, W, model.rope.periods, wrap=True)
    toroidal_rope, rounded_cycles = build_toroidal_rounded_rope(model, H, W)

    g0 = torch.Generator().manual_seed(0)
    x0 = torch.randn(1, 3, 512, 512, generator=g0)
    with torch.no_grad():
        ref_feats = model.forward_features(x0)[0, npt:].cpu().numpy()
        chk_feats = forward_with_intervention(model, x0, fix_special=False, border_mode="none")
        chk_rel = forward_with_intervention(
            model, x0, fix_special=False, border_mode="wrapped_exact", wrap_tables=unwrapped_tables
        )
    print(f"Sanity max abs diff (custom vs timm): {np.max(np.abs(ref_feats - chk_feats)):.2e}")
    print(f"Sanity max abs diff (unwrapped rel vs timm): {np.max(np.abs(ref_feats - chk_rel)):.2e}")

    # 1. Appendix A: Layer 0 shared query baseline (mean over 6 seeds and seed 0)
    with torch.no_grad():
        pe = model.patch_embed(x0)  # (1, 32, 32, 768) or (1, 1024, 768)
        tokens, _ = model._pos_embed(pe)
        tokens = model.norm_pre(tokens)
        pe_patches = tokens[0, npt:]  # (1024, 768)
        norm1_patches = model.blocks[0].norm1(tokens)[0, npt:]
        blk0 = model.blocks[0]
        attn0 = blk0.attn
        qkv = attn0.qkv(blk0.norm1(tokens)).reshape(1, -1, 3, attn0.num_heads, attn0.head_dim).permute(2, 0, 3, 1, 4)
        q0 = qkv[0, 0, :, npt:].transpose(0, 1).reshape(H * W, -1)  # (1024, 768)

        def mean_res_stats(t):
            mu = t.mean(dim=0, keepdim=True)
            res = t - mu
            mn = float(mu.norm().item())
            rn = float(res.norm(dim=-1).mean().item())
            return {"mean_norm": round(mn, 2), "residual_norm": round(rn, 2), "ratio": round(mn / rn, 2)}

        app_a = {
            "after_patch_embed": mean_res_stats(pe_patches),
            "after_blocks0_norm1": mean_res_stats(norm1_patches),
            "layer0_queries": mean_res_stats(q0),
        }
    print("Appendix A:", app_a)

    # 2. Appendix B: Constant-Q/K boundary softmax test in Layer 0 (with special-token RoPE removed)
    with torch.no_grad():
        normed = blk0.norm1(tokens)
        qkv = attn0.qkv(normed).reshape(1, -1, 3, attn0.num_heads, attn0.head_dim).permute(2, 0, 3, 1, 4)
        q, k, _ = qkv.unbind(0)
        q_raw, k_raw = q[0], k[0]
        # Replace every patch's q and k with the spatial mean across patches (constant across positions!)
        q_const = q_raw[:, npt:].mean(dim=1, keepdim=True).expand(-1, H * W, -1).contiguous()
        k_const = k_raw[:, npt:].mean(dim=1, keepdim=True).expand(-1, H * W, -1).contiguous()
        k_spec = k_raw[:, :npt]

        def spec_mass_range(tables):
            cos_y, sin_y, cos_x, sin_x = tables
            pp = patch_to_patch_rel_logits(q_const, k_const, cos_y, sin_y, cos_x, sin_x, H, W, half)
            ps = q_const @ k_spec.transpose(-2, -1)  # un-rotated special-token logits (identical for all patches!)
            all_logits = torch.cat([ps, pp], dim=-1) * attn0.scale
            probs = all_logits.softmax(dim=-1)
            spec_mass = probs[:, :, :npt].sum(dim=-1)  # (nh, 1024)
            return (spec_mass.max(dim=-1).values - spec_mass.min(dim=-1).values).cpu().numpy()

        ord_range = spec_mass_range(unwrapped_tables)
        wrap_range = spec_mass_range(wrapped_tables)
        app_b = {
            "head9_ordinary_range": round(float(ord_range[9]), 6),
            "head9_wrapped_range": float(f"{wrap_range[9]:.2e}"),
            "max_head_ordinary_range": round(float(ord_range.max()), 6),
            "max_head_idx": int(np.argmax(ord_range)),
            "max_head_wrapped_range": float(f"{wrap_range.max():.2e}"),
            "all_heads_ordinary_range": [round(float(v), 6) for v in ord_range],
        }
    print("Appendix B (constant-Q/K boundary softmax):", app_b)

    # 3. 6-seed sweep across all 6 conditions
    seeds = [0, 1, 2, 3, 4, 5]
    inputs = [torch.randn(1, 3, 512, 512, generator=torch.Generator().manual_seed(s)) for s in seeds]

    conditions = [
        ("baseline", False, "none"),
        ("special_only", True, "none"),
        ("toroidal_rounded_only", False, "toroidal_rounded"),
        ("both_toroidal_rounded", True, "toroidal_rounded"),
        ("wrapped_exact_only", False, "wrapped_exact"),
        ("both_wrapped_exact", True, "wrapped_exact"),
    ]

    sweep = {}
    with torch.no_grad():
        for name, fix_sp, bmode in conditions:
            tc = time.time()
            feats_list = []
            pc3_maps = []
            vars_seed0 = None
            for idx, x in enumerate(inputs):
                f = forward_with_intervention(
                    model,
                    x,
                    fix_special=fix_sp,
                    border_mode=bmode,
                    toroidal_rope=toroidal_rope,
                    wrap_tables=wrapped_tables,
                )
                feats_list.append(f)
                pcs, var3 = pca_top3(f)
                pc3_maps.append(pcs[2])
                if idx == 0:
                    vars_seed0 = [round(float(v * 100.0), 2) for v in var3]
            feats_arr = np.stack(feats_list, axis=0)
            kappa = adapted_repeatability_eq4(feats_arr)
            pc3_r = mean_pairwise_abs_corr(pc3_maps)
            sweep[name] = {
                "repeatability_kappa": round(kappa, 4),
                "pc3_mean_abs_r": round(pc3_r, 4),
                "seed0_pc123_var_pct": vars_seed0,
            }
            print(f"  {name:24s}: kappa={kappa:+.4f}, pc3_|r|={pc3_r:.4f}, var={vars_seed0} ({time.time()-tc:.1f}s)")

        # 4. Circular-shift equivariance check on seed 0 (shift by (12, 10) patches = (192, 160) px)
        x0_shifted = torch.roll(inputs[0], shifts=(12 * 16, 10 * 16), dims=(2, 3))
        for label, bmode in [("both_toroidal_rounded", "toroidal_rounded"), ("both_wrapped_exact", "wrapped_exact")]:
            f_a = forward_with_intervention(
                model, inputs[0], fix_special=True, border_mode=bmode, toroidal_rope=toroidal_rope, wrap_tables=wrapped_tables
            )
            f_b = forward_with_intervention(
                model, x0_shifted, fix_special=True, border_mode=bmode, toroidal_rope=toroidal_rope, wrap_tables=wrapped_tables
            )
            pc3_a = pca_top3(f_a)[0][2].reshape(H, W)
            pc3_b = pca_top3(f_b)[0][2].reshape(H, W)
            pc3_a_rolled = np.roll(pc3_a, shift=(12, 10), axis=(0, 1)).ravel()
            r = abs(float(np.corrcoef(pc3_a_rolled, pc3_b.ravel())[0, 1]))
            sweep[label]["circular_shift_abs_r"] = round(r, 6)
            print(f"  circular shift |r| ({label}): {r:.6f}")

    out = {
        "model": "vit_base_patch16_dinov3.lvd1689m",
        "image_size": 512,
        "seeds": seeds,
        "toroidal_rounded_cycles": rounded_cycles,
        "appendix_a": app_a,
        "appendix_b": app_b,
        "conditions": sweep,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    os.makedirs("results", exist_ok=True)
    with open("results/blog_reproduction_vitb16.json", "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"Saved results/blog_reproduction_vitb16.json in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
