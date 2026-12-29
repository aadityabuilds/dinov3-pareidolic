"""
Exact Lin et al. (arXiv:2611.31238) TokenCut Object Discovery (VOC07 trainval, CorLoc %)
Head-to-head comparison on local CPU ($0 Modal cost):
  1. Raw DINOv3 (final-layer keys, native resolution)
  2. Exact Lin et al. PSC (Eqs. 5-6 on 1 white-noise image, 448x448)
  3. Ours: Toroidal RoPE + Bidirectional Prefix Un-rotation (zero calibration)
  4. Ours: Prefix-Only Un-rotation (no toroidal edge seams)
  5. Ours (Toroidal + Bidir) + PSC
  6. Ours (Prefix-Only) + PSC
Also tests final outputs (Lin et al. Table C) on the exact same images!
"""
import os, sys, json, time, math, argparse
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from scipy.sparse.linalg import eigsh
from scipy.ndimage import label as cc_label
import torch
import torch.nn.functional as F
import timm
from timm.layers.pos_embed_sincos import apply_rot_embed_cat

torch.set_num_threads(8)

VOC_ROOT = "/home/ubuntu/repos/dinov3-interp/data/VOCdevkit/VOC2007"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_voc07_trainval(limit=None, seed=0):
    split_file = os.path.join(VOC_ROOT, "ImageSets", "Main", "trainval.txt")
    with open(split_file) as f:
        ids = [line.strip() for line in f if line.strip()]
    if limit is not None and limit < len(ids):
        rng = np.random.RandomState(seed)
        idx = np.sort(rng.choice(len(ids), size=limit, replace=False))
        ids = [ids[i] for i in idx]
    items = []
    for img_id in ids:
        ann_path = os.path.join(VOC_ROOT, "Annotations", f"{img_id}.xml")
        img_path = os.path.join(VOC_ROOT, "JPEGImages", f"{img_id}.jpg")
        root = ET.parse(ann_path).getroot()
        boxes = []
        for obj in root.findall("object"):
            bb = obj.find("bndbox")
            # VOC coordinates are 1-indexed inclusive; TokenCut uses [xmin, ymin, xmax, ymax]
            xmin = float(bb.find("xmin").text) - 1.0
            ymin = float(bb.find("ymin").text) - 1.0
            xmax = float(bb.find("xmax").text)
            ymax = float(bb.find("ymax").text)
            boxes.append([xmin, ymin, xmax, ymax])
        if boxes:
            items.append((img_id, img_path, np.array(boxes, dtype=np.float32)))
    return items


def preprocess_native(img_path, patch_size=16):
    img = Image.open(img_path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0  # H, W, 3
    H, W, _ = arr.shape
    H_c = (H // patch_size) * patch_size
    W_c = (W // patch_size) * patch_size
    arr = arr[:H_c, :W_c, :]
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)  # 1, 3, H_c, W_c
    return x, (H_c // patch_size, W_c // patch_size)


def build_toroidal_rope_2d(rope_tensor, H, W):
    """Snap 2D axial RoPE frequencies to exact integer multiples of (2*pi/H, 2*pi/W)."""
    D = rope_tensor.shape[-1]
    half = D // 2
    sin_orig = rope_tensor[..., :half]
    cos_orig = rope_tensor[..., half:]
    theta = torch.atan2(sin_orig, cos_orig).reshape(H, W, half)

    # Estimate per-channel step along y and x
    d_y = torch.atan2(
        torch.sin(theta[1:, :, :] - theta[:-1, :, :]),
        torch.cos(theta[1:, :, :] - theta[:-1, :, :]),
    ).mean(dim=(0, 1))
    d_x = torch.atan2(
        torch.sin(theta[:, 1:, :] - theta[:, :-1, :]),
        torch.cos(theta[:, 1:, :] - theta[:, :-1, :]),
    ).mean(dim=(0, 1))

    tor_dy = torch.round(d_y * H / (2.0 * math.pi)) * (2.0 * math.pi / H)
    tor_dx = torch.round(d_x * W / (2.0 * math.pi)) * (2.0 * math.pi / W)

    ys = torch.arange(H, device=rope_tensor.device, dtype=rope_tensor.dtype)
    xs = torch.arange(W, device=rope_tensor.device, dtype=rope_tensor.dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    theta_new = grid_y[..., None] * tor_dy + grid_x[..., None] * tor_dx
    theta_flat = theta_new.reshape(H * W, half)
    return torch.cat([torch.sin(theta_flat), torch.cos(theta_flat)], dim=-1)


def install_dinov3_hooks(model):
    """Install hooks supporting Standard, Prefix-Only, Toroidal-Only, and Both-Fixed,
    plus exact extraction of final-layer pre-RoPE patch keys."""
    npt = model.num_prefix_tokens
    state = {
        "toroidal": False,
        "unrot_prefix": False,
        "last_k_pre": None,
        "last_k_post": None,
    }
    n_layers = len(model.blocks)

    for li, blk in enumerate(model.blocks):
        attn = blk.attn
        is_last = (li == n_layers - 1)

        def make_attn_fwd(attn_mod, is_last_layer):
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
                        k_raw[0, :, npt:, :].permute(1, 0, 2).reshape(N - npt, C).detach().numpy()
                    )

                rope_use = rope
                if rope is not None and state["toroidal"]:
                    # Get H, W from state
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

                if is_last_layer:
                    state["last_k_post"] = (
                        k_rot[0, :, npt:, :].permute(1, 0, 2).reshape(N - npt, C).detach().numpy()
                    )

                if not state["unrot_prefix"]:
                    out = F.scaled_dot_product_attention(q_rot, k_rot, v, attn_mask=attn_mask, is_causal=is_causal)
                else:
                    logits = torch.matmul(q_rot * attn_mod.scale, k_rot.transpose(-2, -1))
                    # Replace both mixed directions with un-rotated dot products
                    p2pref = torch.matmul(q_raw[:, :, npt:, :] * attn_mod.scale, k_raw[:, :, :npt, :].transpose(-2, -1))
                    pref2p = torch.matmul(q_raw[:, :, :npt, :] * attn_mod.scale, k_raw[:, :, npt:, :].transpose(-2, -1))
                    logits[:, :, npt:, :npt] = p2pref
                    logits[:, :, :npt, npt:] = pref2p
                    if attn_mask is not None:
                        logits = logits + attn_mask
                    probs = logits.softmax(dim=-1)
                    out = torch.matmul(probs, v)

                out = out.transpose(1, 2).reshape(B, N, C)
                out = attn_mod.norm(out)
                out = attn_mod.proj(out)
                return out
            return attn_fwd

        attn.forward = make_attn_fwd(attn, is_last)
    return state


def lin_moran_z(grid_2d):
    x = grid_2d.astype(np.float64)
    H, W = x.shape
    N0 = H * W
    c = x - x.mean()
    denom = float(np.sum(c * c))
    if denom < 1e-12:
        return 0.0
    num = 2.0 * (np.sum(c[:-1, :] * c[1:, :]) + np.sum(c[:, :-1] * c[:, 1:]))
    Wsum = 2.0 * ((H - 1) * W + H * (W - 1))
    I = (N0 / Wsum) * (num / denom)
    return float((I + 1.0 / (N0 - 1)) / np.sqrt(1.0 / N0))


def fit_psc(F0, grid_hw, mode="leading_run", fixed_s=None):
    """Exact Lin et al. (arXiv:2611.31238) Eqs. 1, 3, 5, 6."""
    N0, D = F0.shape
    H, W = grid_hw
    R0 = F0.astype(np.float64) - F0.astype(np.float64).mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(R0, full_matrices=False)
    lambdas = (S ** 2) / N0
    max_check = min(len(S), 128)
    zs = [lin_moran_z((R0 @ Vt[j]).reshape(H, W)) for j in range(max_check)]

    if fixed_s is not None:
        sel = list(range(min(fixed_s, len(S))))
    elif mode == "leading_run":
        s = 0
        for zv in zs:
            if zv >= 3.0:
                s += 1
            else:
                break
        sel = list(range(s))
    elif mode == "all_z3":
        sel = [j for j, zv in enumerate(zs) if zv >= 3.0]
    else:
        raise ValueError(mode)

    if len(sel) == 0:
        return np.zeros((D, 0)), np.zeros((0,)), 0, zs[:20]

    # Eq. 5: median of positive eigenvalues outside sel
    mask_out = np.ones(len(lambdas), dtype=bool)
    mask_out[sel] = False
    rem = lambdas[mask_out]
    rem = rem[rem > 1e-12]
    med = float(np.median(rem)) if len(rem) > 0 else 1e-6

    Vs = Vt[sel].T  # D, s
    lam_s = lambdas[sel]
    alpha = np.clip(np.sqrt(med / np.maximum(lam_s, 1e-12)), 1e-4, 1.0)
    return Vs, alpha, len(sel), zs[:20]


def apply_psc(F, Vs, alpha):
    if Vs.shape[1] == 0:
        return F
    # f_tilde = f - f @ Vs @ diag(1 - alpha) @ Vs.T
    proj = (F.astype(np.float64) @ Vs) * (1.0 - alpha)[None, :]
    return (F.astype(np.float64) - proj @ Vs.T).astype(np.float32)


def tokencut_bbox(feats, grid_hw, patch_size=16, tau=0.2, eps=1e-5):
    """Exact Wang et al. (CVPR 2022) TokenCut single-object bounding box."""
    H_p, W_p = grid_hw
    N = H_p * W_p
    F_norm = feats.astype(np.float64)
    norms = np.linalg.norm(F_norm, axis=1, keepdims=True)
    F_norm = F_norm / np.maximum(norms, 1e-12)
    A = F_norm @ F_norm.T
    W = np.where(A > tau, 1.0, eps)
    # Generalized eigenproblem (D - W) x = lambda D x
    # <=> S_norm y = (1 - lambda) y where S_norm = D^{-1/2} W D^{-1/2}, x = D^{-1/2} y
    d = np.sum(W, axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    S_norm = W * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]
    S_norm = 0.5 * (S_norm + S_norm.T)
    # 2nd largest eigenvector of S_norm == 2nd smallest of L_sym (15-25x faster than dense eigh)
    vals, vecs = eigsh(S_norm, k=2, which="LA", tol=1e-4, maxiter=200)
    # eigsh returns eigenvalues in ascending order -> index 0 is 2nd largest!
    eigvec = vecs[:, 0] * d_inv_sqrt

    avg = float(np.mean(eigvec))
    bipartition = eigvec > avg
    seed = int(np.argmax(np.abs(eigvec)))
    if not bipartition[seed]:
        bipartition = ~bipartition
        eigvec = -eigvec

    mask_2d = bipartition.reshape(H_p, W_p)
    seed_r, seed_c = divmod(seed, W_p)
    labeled, _ = cc_label(mask_2d)
    seed_lbl = labeled[seed_r, seed_c]
    comp = (labeled == seed_lbl)
    ys, xs = np.where(comp)
    ymin = float(ys.min() * patch_size)
    ymax = float((ys.max() + 1) * patch_size)
    xmin = float(xs.min() * patch_size)
    xmax = float((xs.max() + 1) * patch_size)
    return np.array([xmin, ymin, xmax, ymax], dtype=np.float32)


def max_iou(pred_box, gt_boxes):
    ix1 = np.maximum(pred_box[0], gt_boxes[:, 0])
    iy1 = np.maximum(pred_box[1], gt_boxes[:, 1])
    ix2 = np.minimum(pred_box[2], gt_boxes[:, 2])
    iy2 = np.minimum(pred_box[3], gt_boxes[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_p = max(0.0, (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1]))
    area_g = np.maximum(0.0, (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1]))
    union = area_p + area_g - inter
    return float(np.max(inter / np.maximum(union, 1e-12)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vit_small_patch16_dinov3.lvd1689m")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/home/ubuntu/repos/dinov3-interp/results/tokencut_lin2026/results.json")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    print(f"Loading {args.model}...")
    model = timm.create_model(args.model, pretrained=True, dynamic_img_size=True).float().eval()
    npt = model.num_prefix_tokens
    state = install_dinov3_hooks(model)

    # 1. Fit PSC on 1 white-noise image (448x448, Lin et al. Sec. 3.1 exact formula)
    torch.manual_seed(0)
    raw_noise = torch.clamp(0.2 * torch.randn(1, 3, 448, 448) + 0.5, 0.0, 1.0)
    mean_t = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    x_noise = (raw_noise - mean_t) / std_t

    psc_maps = {}
    for arm_name, tor, unrot in [
        ("raw", False, False),
        ("prefix_only", False, True),
        ("both_fixed", True, True),
    ]:
        state["toroidal"] = tor
        state["unrot_prefix"] = unrot
        state["grid_hw"] = (28, 28)
        with torch.no_grad():
            out_n = model.forward_features(x_noise)[0, npt:].numpy()
        k_pre_n = state["last_k_pre"]
        k_post_n = state["last_k_post"]
        psc_maps[arm_name] = {
            "k_pre_lead": fit_psc(k_pre_n, (28, 28), mode="leading_run"),
            "k_pre_allz3": fit_psc(k_pre_n, (28, 28), mode="all_z3"),
            "k_post_lead": fit_psc(k_post_n, (28, 28), mode="leading_run"),
            "out_lead": fit_psc(out_n, (28, 28), mode="leading_run"),
        }
        print(
            f"[Noise calib {arm_name:11s}] "
            f"k_pre(lead={psc_maps[arm_name]['k_pre_lead'][2]}, allz3={psc_maps[arm_name]['k_pre_allz3'][2]}), "
            f"k_post(lead={psc_maps[arm_name]['k_post_lead'][2]}), "
            f"out(lead={psc_maps[arm_name]['out_lead'][2]})"
        )

    # 2. Load VOC07 trainval
    items = load_voc07_trainval(limit=args.limit, seed=args.seed)
    print(f"Evaluating on N={len(items)} VOC07 trainval images (native resolution)...")

    methods = [
        # Final-layer keys (pre-RoPE)
        "raw_kpre",
        "raw_kpre+psc_lead",
        "raw_kpre+psc_allz3",
        # Final-layer keys (post-RoPE)
        "raw_kpost",
        "raw_kpost+psc_lead",
        # Ours: Prefix-Only (pre-RoPE & post-RoPE)
        "prefix_kpre",
        "prefix_kpre+psc_allz3",
        # Ours: Both Fixed (Toroidal + Bidir Prefix)
        "both_kpre",
        "both_kpre+psc_allz3",
        "both_kpost",
        # Final outputs (Lin et al. Table C)
        "raw_out",
        "raw_out+psc_lead",
        "prefix_out",
        "both_out",
        "both_out+psc_lead",
    ]
    hits = {m: [] for m in methods}

    for idx, (img_id, img_path, gt_boxes) in enumerate(items):
        x_img, grid_hw = preprocess_native(img_path, patch_size=16)
        state["grid_hw"] = grid_hw

        # Pass 1: Raw
        state["toroidal"] = False
        state["unrot_prefix"] = False
        with torch.no_grad():
            f_out_raw = model.forward_features(x_img)[0, npt:].numpy()
        f_kpre_raw = state["last_k_pre"]
        f_kpost_raw = state["last_k_post"]

        # Pass 2: Prefix-Only
        state["toroidal"] = False
        state["unrot_prefix"] = True
        with torch.no_grad():
            f_out_pref = model.forward_features(x_img)[0, npt:].numpy()
        f_kpre_pref = state["last_k_pre"]

        # Pass 3: Both Fixed (Toroidal + Bidir Prefix)
        state["toroidal"] = True
        state["unrot_prefix"] = True
        with torch.no_grad():
            f_out_both = model.forward_features(x_img)[0, npt:].numpy()
        f_kpre_both = state["last_k_pre"]
        f_kpost_both = state["last_k_post"]

        feat_dict = {
            "raw_kpre": f_kpre_raw,
            "raw_kpre+psc_lead": apply_psc(f_kpre_raw, psc_maps["raw"]["k_pre_lead"][0], psc_maps["raw"]["k_pre_lead"][1]),
            "raw_kpre+psc_allz3": apply_psc(f_kpre_raw, psc_maps["raw"]["k_pre_allz3"][0], psc_maps["raw"]["k_pre_allz3"][1]),
            "raw_kpost": f_kpost_raw,
            "raw_kpost+psc_lead": apply_psc(f_kpost_raw, psc_maps["raw"]["k_post_lead"][0], psc_maps["raw"]["k_post_lead"][1]),
            "prefix_kpre": f_kpre_pref,
            "prefix_kpre+psc_allz3": apply_psc(f_kpre_pref, psc_maps["prefix_only"]["k_pre_allz3"][0], psc_maps["prefix_only"]["k_pre_allz3"][1]),
            "both_kpre": f_kpre_both,
            "both_kpre+psc_allz3": apply_psc(f_kpre_both, psc_maps["both_fixed"]["k_pre_allz3"][0], psc_maps["both_fixed"]["k_pre_allz3"][1]),
            "both_kpost": f_kpost_both,
            "raw_out": f_out_raw,
            "raw_out+psc_lead": apply_psc(f_out_raw, psc_maps["raw"]["out_lead"][0], psc_maps["raw"]["out_lead"][1]),
            "prefix_out": f_out_pref,
            "both_out": f_out_both,
            "both_out+psc_lead": apply_psc(f_out_both, psc_maps["both_fixed"]["out_lead"][0], psc_maps["both_fixed"]["out_lead"][1]),
        }

        for mname, F_mat in feat_dict.items():
            box = tokencut_bbox(F_mat, grid_hw, patch_size=16, tau=0.2)
            iou = max_iou(box, gt_boxes)
            hits[mname].append(1 if iou >= 0.5 else 0)

        if (idx + 1) % 25 == 0 or (idx + 1) == len(items):
            el = time.time() - t0
            print(
                f"[{idx+1:4d}/{len(items)}] {el:5.1f}s | "
                f"raw_kpre={100*np.mean(hits['raw_kpre']):5.1f}% "
                f"psc_allz3={100*np.mean(hits['raw_kpre+psc_allz3']):5.1f}% "
                f"kpost={100*np.mean(hits['raw_kpost']):5.1f}% "
                f"kpost+psc={100*np.mean(hits['raw_kpost+psc_lead']):5.1f}% | "
                f"ours_pref={100*np.mean(hits['prefix_kpre']):5.1f}% "
                f"ours_both={100*np.mean(hits['both_kpre']):5.1f}% | "
                f"raw_out={100*np.mean(hits['raw_out']):5.1f}% "
                f"out+psc={100*np.mean(hits['raw_out+psc_lead']):5.1f}% "
                f"both_out={100*np.mean(hits['both_out']):5.1f}%",
                flush=True,
            )

    summary = {
        "model": args.model,
        "n_images": len(items),
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 1),
        "corloc_pct": {m: round(100.0 * float(np.mean(hits[m])), 2) for m in methods},
        "psc_ranks": {
            arm: {k: v[2] for k, v in d.items()} for arm, d in psc_maps.items()
        },
        "per_image_hits": hits,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== FINAL CORLOC (%) ===")
    for m in methods:
        print(f"  {m:24s}: {summary['corloc_pct'][m]:5.2f}%")


if __name__ == "__main__":
    main()
