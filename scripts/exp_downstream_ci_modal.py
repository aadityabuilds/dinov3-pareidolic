"""3-run confidence-interval benchmark evaluation for DINOv3 ViT-B/16 (Before vs. After patch).

Evaluates standard DINO benchmarks on vit_base_patch16_dinov3.lvd1689m before (baseline)
and after closing both positional leaks (both_toroidal: un-rotated special tokens +
toroidal 2D RoPE), across 3 independent runs (seeds 0, 1, 2) to report mean and 95% CI:
  1. Oxford-IIIT Pets (37-class linear probe, 224x224; 3 runs on 90% stratified train folds)
  2. CIFAR-100 (100-class linear probe, 224x224; 3 independent 5k/5k stratified draws)
  3. PASCAL VOC 2012 Semantic Segmentation (21-class frozen linear probe mIoU, 512x512; 3 seeds)
  4. PASCAL VOC 2007 TokenCut Object Localization (CorLoc %, 512x512; 3 independent N=500 draws)
  5. PASCAL VOC 2007 Shifted-Crop Correspondence & Unrelated-Photo Position Bias (3 N=150 draws)

Outputs:
  - results/downstream_benchmarks_ci_vitb16.json

Usage:
  modal run scripts/exp_downstream_ci_modal.py
"""
import json
import math
import os
import time
import modal

app = modal.App("dinov3-downstream-ci-vitb16")
vol = modal.Volume.from_name("dinov3-interp-vol", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "timm>=1.0.20",
        "numpy",
        "scipy",
        "scikit-learn",
        "Pillow",
    )
)

ARMS = [
    ("before", False, "none"),
    ("after", True, "toroidal_rounded"),
]


@app.function(
    image=image,
    gpu="L40S",
    timeout=1200,
    volumes={"/vol": vol},
    env={
        "HF_HOME": "/vol/hf_cache",
        "TORCH_HOME": "/vol/torch_cache",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    },
)
def run_ci_benchmarks():
    import numpy as np
    from scipy.ndimage import label as cc_label
    from sklearn.linear_model import LogisticRegression
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    import torchvision
    import torchvision.transforms as T
    from torchvision.transforms import InterpolationMode
    import timm
    from timm.layers.pos_embed_sincos import apply_rot_embed_cat

    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    DATA_DIR = "/vol/bench_data"
    os.makedirs(DATA_DIR, exist_ok=True)

    model = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=True).to(device).eval()
    npt = model.num_prefix_tokens
    half = getattr(model.blocks[0].attn, "rotate_half", False)

    rope_cache = {}

    def get_toroidal_rope(H: int, W: int):
        if (H, W) in rope_cache:
            return rope_cache[(H, W)]
        ys = (torch.arange(H, dtype=torch.float32, device=device) + 0.5) / H * 2.0 - 1.0
        xs = (torch.arange(W, dtype=torch.float32, device=device) + 0.5) / W * 2.0 - 1.0
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)
        periods = model.rope.periods.detach().float().to(device)
        cycles = torch.round(2.0 / periods)
        ang = 2.0 * math.pi * coords[:, :, None] * (cycles[None, None, :] / 2.0)
        ang = ang.flatten(1)
        ang = ang.repeat(1, 2) if half else ang.repeat_interleave(2, dim=-1)
        rope = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        rope_cache[(H, W)] = rope
        return rope

    @torch.no_grad()
    def forward_batch(x, fix_special: bool, border_mode: str, return_last_keys: bool = False):
        H, W = x.shape[-2] // 16, x.shape[-1] // 16
        tokens = model.patch_embed(x)
        tokens, orig_rope = model._pos_embed(tokens)
        tokens = model.norm_pre(tokens)
        rope_for_patches = get_toroidal_rope(H, W) if border_mode == "toroidal_rounded" else orig_rope

        last_keys = None
        for li, blk in enumerate(model.blocks):
            attn = blk.attn
            normed = blk.norm1(tokens)
            B, N, C = normed.shape
            qkv = attn.qkv(normed).reshape(B, N, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = attn.q_norm(q), attn.k_norm(k)

            if return_last_keys and li == len(model.blocks) - 1:
                last_keys = k[:, :, npt:, :].transpose(1, 2).reshape(B, H * W, C)

            q_rot_p = apply_rot_embed_cat(q[:, :, npt:], rope_for_patches, half=half).type_as(v)
            k_rot_p = apply_rot_embed_cat(k[:, :, npt:], rope_for_patches, half=half).type_as(v)

            if not fix_special:
                q_full = torch.cat([q[:, :, :npt], q_rot_p], dim=2)
                k_full = torch.cat([k[:, :, :npt], k_rot_p], dim=2)
                out = F.scaled_dot_product_attention(q_full, k_full, v, scale=attn.scale)
                out = out.transpose(1, 2).reshape(B, N, C)
            else:
                logits = torch.empty((B, attn.num_heads, N, N), dtype=q.dtype, device=device)
                logits[:, :, :npt, :npt] = q[:, :, :npt] @ k[:, :, :npt].transpose(-2, -1)
                logits[:, :, npt:, :npt] = q[:, :, npt:] @ k[:, :, :npt].transpose(-2, -1)
                logits[:, :, :npt, npt:] = q[:, :, :npt] @ k[:, :, npt:].transpose(-2, -1)
                logits[:, :, npt:, npt:] = q_rot_p @ k_rot_p.transpose(-2, -1)
                probs = (logits * attn.scale).softmax(dim=-1)
                out = (probs @ v).transpose(1, 2).reshape(B, N, C)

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
        if return_last_keys:
            return tokens[:, 0], tokens[:, npt:], last_keys
        return tokens[:, 0], tokens[:, npt:]

    def summarize_runs(vals, decimals=2):
        arr = np.array(vals, dtype=np.float64)
        mean = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        # 95% CI using t_{0.975, df=2} = 4.3027 for n=3 runs; also store se & sd
        ci95 = float(4.30265 * sd / math.sqrt(len(arr))) if len(arr) == 3 else float(1.96 * sd / math.sqrt(max(len(arr), 1)))
        return {
            "runs": [round(float(v), decimals) for v in vals],
            "mean": round(mean, decimals),
            "sd": round(sd, decimals),
            "ci95_halfwidth": round(ci95, decimals),
        }

    def linear_probe(tr_f, tr_y, te_f, te_y):
        tr = tr_f / (np.linalg.norm(tr_f, axis=1, keepdims=True) + 1e-12)
        te = te_f / (np.linalg.norm(te_f, axis=1, keepdims=True) + 1e-12)
        clf = LogisticRegression(C=10.0, max_iter=500, solver="lbfgs")
        clf.fit(tr, tr_y)
        return 100.0 * float((clf.predict(te) == te_y).mean())

    eval_tf_224 = T.Compose([
        T.Resize(256, interpolation=InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    seg_img_tf = T.Compose([
        T.Resize((512, 512), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    results = {"model": "vit_base_patch16_dinov3.lvd1689m", "n_runs": 3, "benchmarks": {}}

    # =========================================================================
    # 1. Oxford-IIIT Pets (37 classes, 3 runs on 90% stratified train subsets)
    # =========================================================================
    print("=== [1/5] Oxford-IIIT Pets (3 runs) ===", flush=True)
    pets_tr = torchvision.datasets.OxfordIIITPet(DATA_DIR, split="trainval", download=True, transform=eval_tf_224)
    pets_te = torchvision.datasets.OxfordIIITPet(DATA_DIR, split="test", download=True, transform=eval_tf_224)
    pets_tr_ld = DataLoader(pets_tr, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    pets_te_ld = DataLoader(pets_te, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    pets_out = {}
    for name, fix_s, bmode in ARMS:
        tr_cat, tr_y = [], []
        for x, y in pets_tr_ld:
            c, p = forward_batch(x.to(device, non_blocking=True), fix_s, bmode)
            tr_cat.append(torch.cat([c, p.mean(1)], -1).cpu().numpy())
            tr_y.append(y.numpy())
        tr_cat, tr_y = np.concatenate(tr_cat), np.concatenate(tr_y)

        te_cat, te_y = [], []
        for x, y in pets_te_ld:
            c, p = forward_batch(x.to(device, non_blocking=True), fix_s, bmode)
            te_cat.append(torch.cat([c, p.mean(1)], -1).cpu().numpy())
            te_y.append(y.numpy())
        te_cat, te_y = np.concatenate(te_cat), np.concatenate(te_y)

        accs = []
        for seed in [0, 1, 2]:
            rng = np.random.RandomState(seed)
            idx = []
            for cls_id in range(37):
                c_idx = np.where(tr_y == cls_id)[0]
                idx.extend(rng.choice(c_idx, size=int(0.9 * len(c_idx)), replace=False).tolist())
            accs.append(linear_probe(tr_cat[idx], tr_y[idx], te_cat, te_y))
        pets_out[name] = summarize_runs(accs, 2)
        print(f"  Pets [{name:6s}]: {pets_out[name]['mean']:.2f} ± {pets_out[name]['ci95_halfwidth']:.2f}% (runs={pets_out[name]['runs']})", flush=True)
    results["benchmarks"]["oxford_pets_linear"] = pets_out

    # =========================================================================
    # 2. CIFAR-100 (100 classes, 3 independent stratified 5k/5k draws)
    # =========================================================================
    print("=== [2/5] CIFAR-100 (3 independent 5k/5k draws) ===", flush=True)
    c100_tr_full = torchvision.datasets.CIFAR100(DATA_DIR, train=True, download=True, transform=eval_tf_224)
    c100_te_full = torchvision.datasets.CIFAR100(DATA_DIR, train=False, download=True, transform=eval_tf_224)
    tr_targets = np.array(c100_tr_full.targets)
    te_targets = np.array(c100_te_full.targets)

    # Pre-select the union of indices across 3 seeds so we only extract once per arm
    seed_tr_idx, seed_te_idx = {}, {}
    for seed in [0, 1, 2]:
        rng = np.random.RandomState(seed)
        ti, ei = [], []
        for c in range(100):
            ti.extend(rng.choice(np.where(tr_targets == c)[0], size=50, replace=False).tolist())
            ei.extend(rng.choice(np.where(te_targets == c)[0], size=50, replace=False).tolist())
        seed_tr_idx[seed] = ti
        seed_te_idx[seed] = ei

    uniq_tr = sorted(set(i for v in seed_tr_idx.values() for i in v))
    uniq_te = sorted(set(i for v in seed_te_idx.values() for i in v))
    tr_map = {orig: pos for pos, orig in enumerate(uniq_tr)}
    te_map = {orig: pos for pos, orig in enumerate(uniq_te)}

    c100_tr_ld = DataLoader(torch.utils.data.Subset(c100_tr_full, uniq_tr), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    c100_te_ld = DataLoader(torch.utils.data.Subset(c100_te_full, uniq_te), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    c100_out = {}
    for name, fix_s, bmode in ARMS:
        tr_cat, tr_y = [], []
        for x, y in c100_tr_ld:
            c, p = forward_batch(x.to(device, non_blocking=True), fix_s, bmode)
            tr_cat.append(torch.cat([c, p.mean(1)], -1).cpu().numpy())
            tr_y.append(y.numpy())
        tr_cat, tr_y = np.concatenate(tr_cat), np.concatenate(tr_y)

        te_cat, te_y = [], []
        for x, y in c100_te_ld:
            c, p = forward_batch(x.to(device, non_blocking=True), fix_s, bmode)
            te_cat.append(torch.cat([c, p.mean(1)], -1).cpu().numpy())
            te_y.append(y.numpy())
        te_cat, te_y = np.concatenate(te_cat), np.concatenate(te_y)

        accs = []
        for seed in [0, 1, 2]:
            ti = [tr_map[i] for i in seed_tr_idx[seed]]
            ei = [te_map[i] for i in seed_te_idx[seed]]
            accs.append(linear_probe(tr_cat[ti], tr_y[ti], te_cat[ei], te_y[ei]))
        c100_out[name] = summarize_runs(accs, 2)
        print(f"  CIFAR100 [{name:6s}]: {c100_out[name]['mean']:.2f} ± {c100_out[name]['ci95_halfwidth']:.2f}% (runs={c100_out[name]['runs']})", flush=True)
    results["benchmarks"]["cifar100_linear"] = c100_out

    # =========================================================================
    # 3. PASCAL VOC 2012 Semantic Segmentation (3 linear-probe training seeds)
    # =========================================================================
    print("=== [3/5] PASCAL VOC 2012 Segmentation (3 seeds, 512x512) ===", flush=True)
    voc_tr = torchvision.datasets.VOCSegmentation(DATA_DIR, year="2012", image_set="train", download=True)
    voc_va = torchvision.datasets.VOCSegmentation(DATA_DIR, year="2012", image_set="val", download=True)

    class SegDS(torch.utils.data.Dataset):
        def __init__(self, base):
            self.base = base
        def __len__(self):
            return len(self.base)
        def __getitem__(self, idx):
            img, mask = self.base[idx]
            x = seg_img_tf(img.convert("RGB"))
            m_full = np.array(mask.resize((512, 512), resample=0), dtype=np.int64)
            m_grid = np.array(mask.resize((32, 32), resample=0), dtype=np.int64)
            return x, torch.from_numpy(m_grid), torch.from_numpy(m_full)

    seg_tr_ld = DataLoader(SegDS(voc_tr), batch_size=8, shuffle=False, num_workers=4, pin_memory=True)
    seg_va_ld = DataLoader(SegDS(voc_va), batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    seg_out = {}
    for name, fix_s, bmode in ARMS:
        tr_feats, tr_masks = [], []
        for x, m_grid, _ in seg_tr_ld:
            _, pat = forward_batch(x.to(device, non_blocking=True), fix_s, bmode)
            tr_feats.append(pat.half().cpu())
            tr_masks.append(m_grid)
        tr_feats, tr_masks = torch.cat(tr_feats), torch.cat(tr_masks)

        va_feats, va_masks = [], []
        for x, _, m_full in seg_va_ld:
            _, pat = forward_batch(x.to(device, non_blocking=True), fix_s, bmode)
            va_feats.append(pat.half().cpu())
            va_masks.append(m_full)
        va_feats, va_masks = torch.cat(va_feats), torch.cat(va_masks)

        mious = []
        for seed in [0, 1, 2]:
            torch.manual_seed(seed)
            head = nn.Sequential(nn.BatchNorm2d(768), nn.Conv2d(768, 21, kernel_size=1)).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
            n_tr = len(tr_feats)
            for _ in range(20):
                head.train()
                perm = torch.randperm(n_tr)
                for i in range(0, n_tr, 32):
                    idx = perm[i : i + 32]
                    f = tr_feats[idx].float().to(device).transpose(1, 2).reshape(-1, 768, 32, 32)
                    m = tr_masks[idx].to(device)
                    loss = F.cross_entropy(head(f), m, ignore_index=255)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                sched.step()

            head.eval()
            conf = np.zeros((21, 21), dtype=np.int64)
            with torch.no_grad():
                for i in range(0, len(va_feats), 32):
                    f = va_feats[i : i + 32].float().to(device).transpose(1, 2).reshape(-1, 768, 32, 32)
                    logits_up = F.interpolate(head(f), size=(512, 512), mode="bilinear", align_corners=False)
                    pred = logits_up.argmax(dim=1).cpu().numpy()
                    gt = va_masks[i : i + 32].numpy()
                    valid = (gt >= 0) & (gt < 21)
                    conf += np.bincount(21 * gt[valid] + pred[valid], minlength=441).reshape(21, 21)
            inter = np.diag(conf)
            union = conf.sum(axis=1) + conf.sum(axis=0) - inter
            mious.append(100.0 * float(np.mean(inter / np.maximum(union, 1))))
        seg_out[name] = summarize_runs(mious, 2)
        print(f"  VOC12 Seg [{name:6s}]: {seg_out[name]['mean']:.2f} ± {seg_out[name]['ci95_halfwidth']:.2f}% (runs={seg_out[name]['runs']})", flush=True)
    results["benchmarks"]["voc2012_seg_miou"] = seg_out

    # =========================================================================
    # 4. PASCAL VOC 2007 TokenCut Localization (3 independent N=500 draws, 512x512)
    # =========================================================================
    print("=== [4/5] PASCAL VOC 2007 TokenCut (3 x N=500 draws) ===", flush=True)
    voc07 = torchvision.datasets.VOCDetection(DATA_DIR, year="2007", image_set="trainval", download=True)

    def parse_boxes(ann):
        s = ann["annotation"]["size"]
        W0, H0 = float(s["width"]), float(s["height"])
        objs = ann["annotation"]["object"]
        if not isinstance(objs, list):
            objs = [objs]
        return [[float(o["bndbox"]["xmin"]) / W0, float(o["bndbox"]["ymin"]) / H0,
                 float(o["bndbox"]["xmax"]) / W0, float(o["bndbox"]["ymax"]) / H0] for o in objs]

    def box_iou(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / max(ua, 1e-12)

    def tokencut_gpu(keys_np, tau=0.8, H=32, W=32):
        preds = []
        bs = 25
        for start in range(0, len(keys_np), bs):
            f = F.normalize(torch.from_numpy(keys_np[start : start + bs]).float().to(device), dim=-1)
            A = (torch.bmm(f, f.transpose(1, 2)) > tau).float()
            eye = torch.eye(H * W, device=device).unsqueeze(0)
            A = A * (1.0 - eye)
            A = torch.where(A == 0.0, torch.full_like(A, 1e-5), A)
            d = A.sum(dim=-1)
            d_inv_sqrt = torch.rsqrt(d)
            L_sym = eye - d_inv_sqrt.unsqueeze(-1) * A * d_inv_sqrt.unsqueeze(-2)
            _, vecs = torch.linalg.eigh(L_sym)
            v_batch = (vecs[:, :, 1] * d_inv_sqrt).cpu().numpy()
            for v in v_batch:
                fg = (v > v.mean()).reshape(H, W)
                if int(fg[0, 0]) + int(fg[0, -1]) + int(fg[-1, 0]) + int(fg[-1, -1]) >= 2:
                    fg = ~fg
                labeled, n_comp = cc_label(fg)
                if n_comp == 0:
                    preds.append([0.0, 0.0, 1.0, 1.0])
                    continue
                sy, sx = divmod(int(np.argmax(np.abs(v) * fg.reshape(-1))), W)
                cid = labeled[sy, sx]
                if cid == 0:
                    cid = int(np.argmax([(labeled == c).sum() for c in range(1, n_comp + 1)])) + 1
                yc, xc = np.where(labeled == cid)
                preds.append([xc.min() / W, yc.min() / H, (xc.max() + 1) / W, (yc.max() + 1) / H])
        return preds

    # 3 disjoint 500-image draws from VOC07 trainval (5,011 images)
    perm_all = np.random.RandomState(42).permutation(len(voc07))
    draws = [perm_all[s * 500 : (s + 1) * 500].tolist() for s in range(3)]
    tc_out = {}
    for name, fix_s, bmode in ARMS:
        run_corlocs = []
        for s in range(3):
            imgs, boxes = [], []
            for idx in draws[s]:
                im, ann = voc07[idx]
                imgs.append(seg_img_tf(im.convert("RGB")))
                boxes.append(parse_boxes(ann))
            x_all = torch.stack(imgs, dim=0)
            keys = []
            for i in range(0, len(x_all), 8):
                _, _, kl = forward_batch(x_all[i : i + 8].to(device), fix_s, bmode, return_last_keys=True)
                keys.append(kl.cpu().numpy())
            keys = np.concatenate(keys, axis=0)
            preds = tokencut_gpu(keys, tau=0.8)
            hits = [int(any(box_iou(preds[j], gb) >= 0.5 for gb in boxes[j])) for j in range(len(boxes))]
            run_corlocs.append(100.0 * float(np.mean(hits)))
        tc_out[name] = summarize_runs(run_corlocs, 2)
        print(f"  TokenCut [{name:6s}]: {tc_out[name]['mean']:.2f} ± {tc_out[name]['ci95_halfwidth']:.2f}% (runs={tc_out[name]['runs']})", flush=True)
    results["benchmarks"]["voc07_tokencut_corloc"] = tc_out

    # =========================================================================
    # 5. Shifted-Crop Correspondence & Unrelated-Photo Position Bias (3 x N=150)
    # =========================================================================
    print("=== [5/5] Correspondence & Cross-Image Position Bias (3 x N=150 draws) ===", flush=True)
    crop_tf = T.Compose([
        T.Resize(336, interpolation=InterpolationMode.BICUBIC),
        T.CenterCrop(336),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ov_a = [r * 14 + c for r in range(4, 14) for c in range(4, 14)]
    ov_b = [r * 14 + c for r in range(0, 10) for c in range(0, 10)]
    gy14, gx14 = np.meshgrid(np.arange(14), np.arange(14), indexing="ij")
    coords14 = np.stack([gy14.reshape(-1), gx14.reshape(-1)], axis=-1).astype(np.float32)

    shift_key_out, shift_out_out, bias_key_out = {}, {}, {}
    for name, fix_s, bmode in ARMS:
        rk_list, ro_list, rb_list = [], [], []
        for s in range(3):
            cA, cB = [], []
            for idx in draws[s][:150]:
                im, _ = voc07[idx]
                t336 = crop_tf(im.convert("RGB"))
                cA.append(t336[:, :224, :224])
                cB.append(t336[:, 64:288, 64:288])
            xA, xB = torch.stack(cA), torch.stack(cB)
            oA, kA, oB, kB = [], [], [], []
            for i in range(0, 150, 30):
                _, pA, klA = forward_batch(xA[i : i + 30].to(device), fix_s, bmode, return_last_keys=True)
                _, pB, klB = forward_batch(xB[i : i + 30].to(device), fix_s, bmode, return_last_keys=True)
                oA.append(F.normalize(pA, dim=-1).cpu().numpy())
                kA.append(F.normalize(klA, dim=-1).cpu().numpy())
                oB.append(F.normalize(pB, dim=-1).cpu().numpy())
                kB.append(F.normalize(klB, dim=-1).cpu().numpy())
            oA, kA, oB, kB = np.concatenate(oA), np.concatenate(kA), np.concatenate(oB), np.concatenate(kB)

            def shift_nn(FA, FB):
                hits = sum(int(((FA[i, ov_a] @ FB[i].T).argmax(-1) == np.array(ov_b)).sum()) for i in range(len(FA)))
                return 100.0 * hits / (len(FA) * len(ov_a))

            def cross_bias(F_arr):
                corrs = []
                for i in range(120):
                    j = (i + 30) % 150
                    nn_i = (F_arr[i] @ F_arr[j].T).argmax(-1)
                    c2 = coords14[nn_i]
                    corrs.append(0.5 * (np.corrcoef(coords14[:, 0], c2[:, 0])[0, 1] + np.corrcoef(coords14[:, 1], c2[:, 1])[0, 1]))
                return float(np.mean(corrs))

            rk_list.append(shift_nn(kA, kB))
            ro_list.append(shift_nn(oA, oB))
            rb_list.append(cross_bias(kA))

        shift_key_out[name] = summarize_runs(rk_list, 2)
        shift_out_out[name] = summarize_runs(ro_list, 2)
        bias_key_out[name] = summarize_runs(rb_list, 3)
        print(
            f"  Corr [{name:6s}]: ShiftKey={shift_key_out[name]['mean']:.2f}±{shift_key_out[name]['ci95_halfwidth']:.2f}%, "
            f"ShiftOut={shift_out_out[name]['mean']:.2f}±{shift_out_out[name]['ci95_halfwidth']:.2f}%, "
            f"BiasR={bias_key_out[name]['mean']:.3f}±{bias_key_out[name]['ci95_halfwidth']:.3f}",
            flush=True,
        )

    results["benchmarks"]["shifted_crop_nn_keys"] = shift_key_out
    results["benchmarks"]["shifted_crop_nn_outputs"] = shift_out_out
    results["benchmarks"]["unrelated_photo_pos_bias_keys_r"] = bias_key_out
    results["elapsed_sec"] = round(time.time() - t0, 1)
    vol.commit()
    return results


@app.local_entrypoint()
def main():
    res = run_ci_benchmarks.remote()
    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        "downstream_benchmarks_ci_vitb16.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved -> {out_path} ({res['elapsed_sec']}s)")
    print(json.dumps(res, indent=2))
