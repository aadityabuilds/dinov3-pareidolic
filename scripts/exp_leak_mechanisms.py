"""Reproduce Leak 1 (un-rotated special tokens) and Leak 2 (finite image borders)
mechanistic experiments and figures for DINOv3 ViT-B/16.

Reproduces:
  1. Appendix A: Layer 0 query alignment (mean pairwise cosine similarity and norm ratios).
  2. Leak 1 (Layer 0 Head 9): Special-token attention maps and Layer 0 cross-seed
     repeatability with vs. without special-token RoPE.
  3. Leak 2 (Layer 1 Head 2 + depth trajectory): With special-token RoPE off,
     directional downward attention, image-patch attention maps, Layer 1 Head 2
     cross-seed repeatability, and Layers 0-11 repeatability for finite vs. wrapped borders.

Outputs:
  - results/leak_mechanisms_vitb16.json
  - figures/layer0_special_attn.png
  - figures/layer1_border_attn.png

Usage:
  python3 scripts/exp_leak_mechanisms.py
"""

import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
import timm
from timm.layers.pos_embed_sincos import apply_rot_embed_cat
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reproduce_blog import build_displacement_tables, patch_to_patch_rel_logits


def pairwise_spatial_repeatability(arr: np.ndarray) -> float:
    """Mean pairwise cosine similarity across seeds after subtracting each image's spatial mean.

    arr: (N_seeds, P, D)
    """
    centered = arr - arr.mean(axis=1, keepdims=True)
    flat = centered.reshape(centered.shape[0], -1)
    norms = np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12
    flat = flat / norms
    sims = []
    for i in range(len(flat)):
        for j in range(i + 1, len(flat)):
            sims.append(float(np.dot(flat[i], flat[j])))
    return float(np.mean(sims))


def mean_pairwise_patch_cosine(x: torch.Tensor) -> float:
    """Mean off-diagonal cosine similarity across P patch vectors of shape (P, D)."""
    x = F.normalize(x.float(), dim=-1)
    gram = x @ x.T
    P = x.shape[0]
    return float((gram.sum() - P) / (P * (P - 1)))


def save_three_panel_heatmap(maps, titles, cbar_label, out_path):
    vmin = min(float(m.min()) for m in maps)
    vmax = max(float(m.max()) for m in maps)

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6), dpi=220)
    fig.patch.set_facecolor("white")

    for ax, m, title in zip(axes, maps, titles):
        im = ax.imshow(m, cmap="magma", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=12, pad=10, color="#1a1a1a")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#d0d0d0")
            spine.set_linewidth(0.8)

    plt.subplots_adjust(left=0.02, right=0.88, top=0.86, bottom=0.05, wspace=0.08)
    cbar_ax = fig.add_axes([0.90, 0.08, 0.018, 0.76])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label(cbar_label, fontsize=10, color="#333333", labelpad=8)
    cbar.ax.tick_params(labelsize=9, colors="#444444")
    cbar.outline.set_edgecolor("#d0d0d0")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


def run_layer0_special_token_experiment(model, seeds, H, W):
    n_prefix = model.num_prefix_tokens
    blk0 = model.blocks[0]
    attn = blk0.attn

    cos_pe, cos_ln, cos_q = [], [], []
    norm_h9_out, norm_attn_out, norm_h9_maps = [], [], []
    nospec_h9_out, nospec_attn_out, nospec_h9_maps = [], [], []

    for seed in seeds:
        g = torch.Generator().manual_seed(seed)
        img = torch.randn(1, 3, 512, 512, generator=g)
        with torch.no_grad():
            x_pe = model.patch_embed(img)
            x, rot = model._pos_embed(x_pe)
            cos_pe.append(mean_pairwise_patch_cosine(x[0, n_prefix:]))

            y = blk0.norm1(x)
            cos_ln.append(mean_pairwise_patch_cosine(y[0, n_prefix:]))

            B, N, C = y.shape
            qkv_bias = (
                torch.cat((attn.q_bias, attn.k_bias, attn.v_bias))
                if attn.q_bias is not None
                else attn.qkv.bias
            )
            qkv = (
                F.linear(y, attn.qkv.weight, qkv_bias)
                .reshape(B, N, 3, attn.num_heads, -1)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = attn.q_norm(qkv[0])[0], attn.k_norm(qkv[1])[0], qkv[2][0]
            q_flat = q[:, n_prefix:].transpose(0, 1).reshape(H * W, C)
            cos_q.append(mean_pairwise_patch_cosine(q_flat))

            qp = apply_rot_embed_cat(q[:, n_prefix:], rot, half=model.rope.rotate_half)
            kp = apply_rot_embed_cat(k[:, n_prefix:], rot, half=model.rope.rotate_half)
            qf = torch.cat([q[:, :n_prefix], qp], dim=1)
            kf = torch.cat([k[:, :n_prefix], kp], dim=1)

            # Normal RoPE
            logits_norm = torch.matmul(qf, kf.transpose(-2, -1)) * attn.scale
            probs_norm = logits_norm.softmax(dim=-1)
            ho_norm = torch.matmul(probs_norm, v)
            out_norm = attn.proj(ho_norm.transpose(0, 1).reshape(1, N, C))
            norm_h9_out.append(ho_norm[9, n_prefix:].numpy())
            norm_attn_out.append(out_norm[0, n_prefix:].numpy())
            norm_h9_maps.append(probs_norm[9, n_prefix:, :n_prefix].sum(dim=-1).numpy().reshape(H, W))

            # Without special-token RoPE
            logits_ns = torch.matmul(q, k.transpose(-2, -1))
            logits_ns[:, n_prefix:, n_prefix:] = torch.matmul(qp, kp.transpose(-2, -1))
            probs_ns = (logits_ns * attn.scale).softmax(dim=-1)
            ho_ns = torch.matmul(probs_ns, v)
            out_ns = attn.proj(ho_ns.transpose(0, 1).reshape(1, N, C))
            nospec_h9_out.append(ho_ns[9, n_prefix:].numpy())
            nospec_attn_out.append(out_ns[0, n_prefix:].numpy())
            nospec_h9_maps.append(probs_ns[9, n_prefix:, :n_prefix].sum(dim=-1).numpy().reshape(H, W))

    return {
        "appendix_a_cosine": {
            "after_patch_embed_mean": round(float(np.mean(cos_pe)), 4),
            "after_blocks0_norm1_mean": round(float(np.mean(cos_ln)), 4),
            "layer0_queries_mean": round(float(np.mean(cos_q)), 4),
        },
        "layer0_head9_repeatability": {
            "normal_rope": round(pairwise_spatial_repeatability(np.stack(norm_h9_out)), 4),
            "without_special_token_rope": round(pairwise_spatial_repeatability(np.stack(nospec_h9_out)), 4),
        },
        "layer0_full_attn_repeatability": {
            "normal_rope": round(pairwise_spatial_repeatability(np.stack(norm_attn_out)), 4),
            "without_special_token_rope": round(pairwise_spatial_repeatability(np.stack(nospec_attn_out)), 4),
        },
        "maps": {
            "seed0_normal": norm_h9_maps[0],
            "seed1_normal": norm_h9_maps[1],
            "seed0_no_special_rope": nospec_h9_maps[0],
        },
    }


def run_border_leak_experiment(model, seeds, H, W):
    n_prefix = model.num_prefix_tokens
    periods = model.rope.periods.detach().float()
    rotate_half = model.rope.rotate_half
    cy_f, sy_f, cx_f, sx_f = build_displacement_tables(H, W, periods, wrap=False)
    cy_w, sy_w, cx_w, sx_w = build_displacement_tables(H, W, periods, wrap=True)

    ys = np.arange(H)[:, None].repeat(W, axis=1).reshape(-1)
    xs = np.arange(W)[None, :].repeat(H, axis=0).reshape(-1)

    results = {}
    maps_out = {}

    for label, wrap in [("finite_borders", False), ("wrapped_offsets", True)]:
        cy, sy, cx, sx = (cy_w, sy_w, cx_w, sx_w) if wrap else (cy_f, sy_f, cx_f, sx_f)
        layer_attn = [[] for _ in range(len(model.blocks))]
        layer_blk = [[] for _ in range(len(model.blocks))]
        final_norm = []
        l1_h2_out = []
        l1_h2_patch_maps = []
        center_dx, center_dy = [], []

        for seed in seeds:
            g = torch.Generator().manual_seed(seed)
            img = torch.randn(1, 3, 512, 512, generator=g)
            with torch.no_grad():
                x = model.patch_embed(img)
                x, _ = model._pos_embed(x)
                for li, blk in enumerate(model.blocks):
                    y = blk.norm1(x)
                    attn = blk.attn
                    B, N, C = y.shape
                    qkv_bias = (
                        torch.cat((attn.q_bias, attn.k_bias, attn.v_bias))
                        if attn.q_bias is not None
                        else attn.qkv.bias
                    )
                    qkv = (
                        F.linear(y, attn.qkv.weight, qkv_bias)
                        .reshape(B, N, 3, attn.num_heads, -1)
                        .permute(2, 0, 3, 1, 4)
                    )
                    q, k, v = attn.q_norm(qkv[0])[0], attn.k_norm(qkv[1])[0], qkv[2][0]

                    logits = torch.matmul(q, k.transpose(-2, -1))
                    logits[:, n_prefix:, n_prefix:] = patch_to_patch_rel_logits(
                        q[:, n_prefix:], k[:, n_prefix:], cy, sy, cx, sx, H, W, rotate_half
                    )
                    probs = (logits * attn.scale).softmax(dim=-1)
                    head_out = torch.matmul(probs, v)
                    out = attn.proj(head_out.transpose(0, 1).reshape(1, N, C))

                    if li == 1:
                        l1_h2_out.append(head_out[2, n_prefix:].numpy())
                        p_patch = probs[2, n_prefix:, n_prefix:].numpy()
                        l1_h2_patch_maps.append(p_patch.sum(axis=-1).reshape(H, W))
                        p_norm = p_patch / (p_patch.sum(axis=1, keepdims=True) + 1e-12)
                        dx = (p_norm @ xs - xs).reshape(H, W)
                        dy = (p_norm @ ys - ys).reshape(H, W)
                        center_dx.append(float(dx[16, 16]))
                        center_dy.append(float(dy[16, 16]))

                    layer_attn[li].append(out[0, n_prefix:].numpy())
                    x = x + (blk.gamma_1 * out if blk.gamma_1 is not None else out)
                    mlp_out = blk.mlp(blk.norm2(x))
                    x = x + (blk.gamma_2 * mlp_out if blk.gamma_2 is not None else mlp_out)
                    layer_blk[li].append(x[0, n_prefix:].numpy())

                x_norm = model.norm(x)
                final_norm.append(x_norm[0, n_prefix:].numpy())

        m0 = l1_h2_patch_maps[0]
        results[label] = {
            "layer1_head2_output_repeatability": round(pairwise_spatial_repeatability(np.stack(l1_h2_out)), 4),
            "layer1_head2_center_mean_dx": round(float(np.mean(center_dx)), 2),
            "layer1_head2_center_mean_dy": round(float(np.mean(center_dy)), 2),
            "layer1_head2_seed0_patch_weight": {
                "top_row_mean": round(float(m0[0, :].mean()), 3),
                "mid_row_mean": round(float(m0[16, :].mean()), 3),
                "bottom_row_mean": round(float(m0[-1, :].mean()), 3),
            },
            "layer_attn_repeatability": [
                round(pairwise_spatial_repeatability(np.stack(layer_attn[li])), 4)
                for li in range(len(model.blocks))
            ],
            "layer_block_repeatability": [
                round(pairwise_spatial_repeatability(np.stack(layer_blk[li])), 4)
                for li in range(len(model.blocks))
            ],
            "final_norm_repeatability": round(pairwise_spatial_repeatability(np.stack(final_norm)), 4),
        }
        maps_out[label] = l1_h2_patch_maps

    return results, maps_out


def main():
    t0 = time.time()
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    seeds = list(range(6))
    H = W = 32

    model = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=True).eval()

    leak1 = run_layer0_special_token_experiment(model, seeds, H, W)
    leak2_res, leak2_maps = run_border_leak_experiment(model, seeds, H, W)

    save_three_panel_heatmap(
        [
            leak1["maps"]["seed0_normal"],
            leak1["maps"]["seed1_normal"],
            leak1["maps"]["seed0_no_special_rope"],
        ],
        ["Noise image 1", "Noise image 2", "Without special-token RoPE"],
        "Special-token weight",
        os.path.join(repo_root, "figures", "layer0_special_attn.png"),
    )

    save_three_panel_heatmap(
        [
            leak2_maps["finite_borders"][0],
            leak2_maps["finite_borders"][1],
            leak2_maps["wrapped_offsets"][0],
        ],
        ["Noise image 1", "Noise image 2", "Without image borders"],
        "Image-patch attention weight",
        os.path.join(repo_root, "figures", "layer1_border_attn.png"),
    )

    out = {
        "model": "vit_base_patch16_dinov3.lvd1689m",
        "image_size": 512,
        "seeds": seeds,
        "appendix_a_cosine": leak1["appendix_a_cosine"],
        "leak1_special_tokens": {
            "layer0_head9_repeatability": leak1["layer0_head9_repeatability"],
            "layer0_full_attn_repeatability": leak1["layer0_full_attn_repeatability"],
        },
        "leak2_finite_borders_with_special_token_rope_off": leak2_res,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    out_json = os.path.join(repo_root, "results", "leak_mechanisms_vitb16.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
