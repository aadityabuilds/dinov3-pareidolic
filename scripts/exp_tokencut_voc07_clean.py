"""
Clean, fast, exact Lin et al. (arXiv:2611.31238) TokenCut VOC07 trainval benchmark on CPU.
Follows official TokenCut (Wang et al. CVPR 2022) including corner-flip foreground selection
and native resolution cropping to multiples of 16.
Evaluates N=250 VOC07 trainval images across 6 test-time arms on DINOv3-S/16 final-layer keys:
  1. Raw DINOv3-S/16
  2. Exact Lin et al. PSC (s=16 on 1 white-noise image, 448x448)
  3. Ours: Prefix-Only Un-rotation (zero calibration, no edge wrap)
  4. Ours: Toroidal RoPE + Bidir Prefix (zero calibration)
  5. Ours (Prefix-Only) + PSC
  6. Ours (Toroidal + Bidir) + PSC
Reports both (a) uncentered TokenCut across tau sweep (like Lin et al. VOC07) and
(b) mean-centered TokenCut at fixed tau=0.2 (threshold-free fairness check),
plus paired bootstrap 95% CIs!
"""
import os, sys, json, time, math, argparse
import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.ndimage import label as cc_label
import torch
import timm

sys.path.insert(0, "/home/ubuntu/repos/dinov3-interp/src")
from exp_tokencut_lin2026 import (
    load_voc07_trainval, preprocess_native, install_dinov3_hooks,
    fit_psc, apply_psc, max_iou, IMAGENET_MEAN, IMAGENET_STD
)

torch.set_num_threads(8)


def official_tokencut_bbox(feats, grid_hw, patch_size=16, tau=0.2, eps=1e-5, corner_check=True):
    """Official TokenCut (Wang et al., CVPR 2022) ncut + detect_box."""
    H_p, W_p = grid_hw
    N = H_p * W_p
    F_norm = feats.astype(np.float64)
    F_norm = F_norm / np.maximum(np.linalg.norm(F_norm, axis=1, keepdims=True), 1e-12)
    A = F_norm @ F_norm.T
    frac = float((A > tau).mean())
    if frac > 0.995 or frac < 0.005:
        return np.array([0.0, 0.0, W_p * patch_size, H_p * patch_size], dtype=np.float32)

    W = np.where(A > tau, 1.0, eps)
    d = np.sum(W, axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    S_norm = W * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]
    S_norm = 0.5 * (S_norm + S_norm.T)
    try:
        _, vecs = eigsh(S_norm, k=2, which="LA", tol=1e-3, maxiter=120)
        eigvec = vecs[:, 0] * d_inv_sqrt
    except Exception:
        return np.array([0.0, 0.0, W_p * patch_size, H_p * patch_size], dtype=np.float32)

    bipartition = eigvec > float(np.mean(eigvec))
    seed = int(np.argmax(np.abs(eigvec)))
    if not bipartition[seed]:
        bipartition = ~bipartition
        eigvec = -eigvec

    mask_2d = bipartition.reshape(H_p, W_p)
    if corner_check:
        # Official TokenCut: if >= 2 of the 4 image corners are in foreground, flip!
        corners = int(mask_2d[0, 0]) + int(mask_2d[0, -1]) + int(mask_2d[-1, 0]) + int(mask_2d[-1, -1])
        if corners >= 2:
            mask_2d = ~mask_2d
            eigvec = -eigvec
            # Re-pick seed inside the flipped foreground mask
            fg_idx = np.where(mask_2d.reshape(-1))[0]
            if len(fg_idx) == 0:
                return np.array([0.0, 0.0, W_p * patch_size, H_p * patch_size], dtype=np.float32)
            seed = int(fg_idx[np.argmax(np.abs(eigvec[fg_idx]))])

    sr, sc = divmod(seed, W_p)
    labeled, _ = cc_label(mask_2d)
    seed_lbl = labeled[sr, sc]
    if seed_lbl == 0:
        # Fallback to largest connected component
        vals, counts = np.unique(labeled[labeled > 0], return_counts=True)
        if len(vals) == 0:
            return np.array([0.0, 0.0, W_p * patch_size, H_p * patch_size], dtype=np.float32)
        seed_lbl = vals[np.argmax(counts)]
    comp = (labeled == seed_lbl)
    ys, xs = np.where(comp)
    return np.array(
        [xs.min() * patch_size, ys.min() * patch_size, (xs.max() + 1) * patch_size, (ys.max() + 1) * patch_size],
        dtype=np.float32,
    )


def paired_bootstrap_ci(a, b, n_boot=5000, seed=42):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1) * 100.0
    return {
        "delta_pp": round(float(diff.mean() * 100.0), 2),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 2),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vit_small_patch16_dinov3.lvd1689m")
    ap.add_argument("--limit", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/home/ubuntu/repos/dinov3-interp/results/tokencut_lin2026/vits_n250_clean.json")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    print(f"Loading {args.model}...", flush=True)
    model = timm.create_model(args.model, pretrained=True, dynamic_img_size=True).float().eval()
    npt = model.num_prefix_tokens
    state = install_dinov3_hooks(model)

    # Fit PSC on 1 white-noise image (448x448, exact Lin et al. Sec. 3.1)
    torch.manual_seed(0)
    raw_noise = torch.clamp(0.2 * torch.randn(1, 3, 448, 448) + 0.5, 0.0, 1.0)
    x_noise = (raw_noise - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    psc = {}
    for arm, tor, unrot in [("raw", False, False), ("prefix", False, True), ("both", True, True)]:
        state["toroidal"] = tor
        state["unrot_prefix"] = unrot
        state["grid_hw"] = (28, 28)
        with torch.no_grad():
            model.forward_features(x_noise)
        k_n = state["last_k_pre"]
        # Use fixed_s=16 for raw (matches Lin et al. Table 4b optimal DINOv3 s=13-16) and leading_run for others
        Vs16, al16, _, _ = fit_psc(k_n, (28, 28), fixed_s=16)
        Vs_lead, al_lead, s_lead, _ = fit_psc(k_n, (28, 28), mode="leading_run")
        psc[arm] = {"s16": (Vs16, al16), "lead": (Vs_lead, al_lead, s_lead)}
        print(f"[Noise calib {arm:6s}] leading_run s={s_lead}", flush=True)

    # Extract features on N VOC07 trainval images
    items = load_voc07_trainval(limit=args.limit, seed=args.seed)
    print(f"Extracting final-layer keys for N={len(items)} VOC07 trainval images...", flush=True)
    arms = ["raw", "psc_s16", "prefix_only", "both_fixed", "prefix+psc16", "both+psc16"]
    feats = {a: [] for a in arms}
    grids, gts = [], []

    for idx, (img_id, img_path, gt_boxes) in enumerate(items):
        x_img, ghw = preprocess_native(img_path, 16)
        state["grid_hw"] = ghw
        grids.append(ghw)
        gts.append(gt_boxes)

        state["toroidal"] = False
        state["unrot_prefix"] = False
        with torch.no_grad():
            model.forward_features(x_img)
        k_raw = state["last_k_pre"]

        state["toroidal"] = False
        state["unrot_prefix"] = True
        with torch.no_grad():
            model.forward_features(x_img)
        k_pref = state["last_k_pre"]

        state["toroidal"] = True
        state["unrot_prefix"] = True
        with torch.no_grad():
            model.forward_features(x_img)
        k_both = state["last_k_pre"]

        feats["raw"].append(k_raw)
        feats["psc_s16"].append(apply_psc(k_raw, *psc["raw"]["s16"]))
        feats["prefix_only"].append(k_pref)
        feats["both_fixed"].append(k_both)
        feats["prefix+psc16"].append(apply_psc(k_pref, *psc["prefix"]["s16"]))
        feats["both+psc16"].append(apply_psc(k_both, *psc["both"]["s16"]))

        if (idx + 1) % 50 == 0 or (idx + 1) == len(items):
            print(f"  extracted {idx+1}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)

    # Evaluate 1: Uncentered TokenCut across tau in {0.2, 0.5, 0.6, 0.7, 0.8}
    taus_u = [0.2, 0.5, 0.6, 0.7, 0.8]
    uncentered = {a: {} for a in arms}
    best_u_hits = {}
    best_u_tau = {}
    print("\n=== UNCENTERED TokenCut (official corner-check, N=%d VOC07) ===" % len(items), flush=True)
    print("arm           | " + " ".join(f"t={t:.1f}" for t in taus_u) + " | BEST", flush=True)
    for a in arms:
        best_val, best_h, best_t = -1.0, None, None
        row = []
        for t in taus_u:
            h = [1 if max_iou(official_tokencut_bbox(feats[a][i], grids[i], 16, tau=t, corner_check=True), gts[i]) >= 0.5 else 0 for i in range(len(items))]
            score = 100.0 * float(np.mean(h))
            uncentered[a][str(t)] = round(score, 2)
            row.append(f"{score:5.1f}")
            if score > best_val:
                best_val, best_h, best_t = score, h, t
        best_u_hits[a] = best_h
        best_u_tau[a] = best_t
        print(f"{a:13s} | " + " ".join(row) + f" | {best_val:5.2f}% (t={best_t})", flush=True)

    # Evaluate 2: Centered (F - mean) TokenCut at fixed tau=0.2 (threshold-free!)
    print("\n=== CENTERED (F - mean) TokenCut at fixed tau=0.2 (N=%d VOC07) ===" % len(items), flush=True)
    centered_hits = {}
    centered_scores = {}
    for a in arms:
        h = [
            1 if max_iou(
                official_tokencut_bbox(feats[a][i] - feats[a][i].mean(0, keepdims=True), grids[i], 16, tau=0.2, corner_check=True),
                gts[i],
            ) >= 0.5 else 0
            for i in range(len(items))
        ]
        centered_hits[a] = h
        centered_scores[a] = round(100.0 * float(np.mean(h)), 2)
        print(f"  {a:13s}: {centered_scores[a]:5.2f}%", flush=True)

    # Paired bootstrap CIs (both best-tau uncentered and fixed-tau centered)
    pairs = [
        ("psc_s16", "raw"),
        ("both_fixed", "raw"),
        ("prefix_only", "raw"),
        ("both_fixed", "psc_s16"),
        ("both+psc16", "psc_s16"),
        ("prefix+psc16", "psc_s16"),
    ]
    cis_u = {f"{x}_vs_{y}": paired_bootstrap_ci(best_u_hits[x], best_u_hits[y]) for x, y in pairs}
    cis_c = {f"{x}_vs_{y}": paired_bootstrap_ci(centered_hits[x], centered_hits[y]) for x, y in pairs}

    print("\n=== PAIRED BOOTSTRAP 95% CIs (Uncentered Best-tau) ===", flush=True)
    for k, v in cis_u.items():
        print(f"  {k:24s}: {v['delta_pp']:+6.2f} pp [{v['ci95_lo']:+6.2f}, {v['ci95_hi']:+6.2f}]")

    print("\n=== PAIRED BOOTSTRAP 95% CIs (Centered fixed tau=0.2) ===", flush=True)
    for k, v in cis_c.items():
        print(f"  {k:24s}: {v['delta_pp']:+6.2f} pp [{v['ci95_lo']:+6.2f}, {v['ci95_hi']:+6.2f}]")

    res = {
        "model": args.model,
        "n_images": len(items),
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 1),
        "uncentered_corloc_pct": uncentered,
        "uncentered_best_tau": best_u_tau,
        "centered_tau02_corloc_pct": centered_scores,
        "paired_cis_uncentered_best": cis_u,
        "paired_cis_centered_tau02": cis_c,
    }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved to {args.out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
