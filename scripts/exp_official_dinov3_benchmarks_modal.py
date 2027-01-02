"""Official DINOv3 Model Card benchmark suite for DINOv3 ViT-B/16 (Before vs. After patch).

Evaluates vit_base_patch16_dinov3.lvd1689m before (baseline) and after closing both
positional leaks (both_toroidal: un-rotated special tokens + toroidal 2D RoPE) on the
five openly downloadable official DINOv3 Model Card benchmarks:
  1. ADE20K Semantic Segmentation (150-class frozen linear probe, 512x512, mIoU %, 3 seeds)
  2. NYUv2 Monocular Depth Estimation (frozen linear probe, 480x640, RMSE ↓, 3 seeds)
  3. DAVIS-2017 Video Object Segmentation (zero-shot label propagation, J&F %, 30 val videos)
  4. SPair-71k Semantic Correspondence (zero-shot patch NN, 512x512, PCK@0.1 bbox %, test split)
  5. ROxford-5k Image Retrieval (zero-shot [CLS] cosine NN, 512x512, Hard & Medium mAP %)

Outputs:
  - results/official_dinov3_benchmarks_vitb16.json

Usage:
  modal run scripts/exp_official_dinov3_benchmarks_modal.py
"""
import json
import math
import os
import time
import modal

app = modal.App("dinov3-official-benchmarks-vitb16")
vol = modal.Volume.from_name("dinov3-interp-vol", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "unzip", "tar")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "timm>=1.0.20",
        "datasets>=2.18.0",
        "numpy",
        "scipy",
        "scikit-image",
        "Pillow",
    )
)

ARMS = [
    ("before", False, "none"),
    ("after", True, "toroidal_rounded"),
]


def _make_dinov3_runner(device):
    import timm
    import torch
    from timm.layers.pos_embed_sincos import apply_rot_embed_cat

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
    def forward_batch(x, fix_special: bool, border_mode: str):
        H, W = x.shape[-2] // 16, x.shape[-1] // 16
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tokens = model.patch_embed(x)
            tokens, orig_rope = model._pos_embed(tokens)
            tokens = model.norm_pre(tokens)
            rope_for_patches = get_toroidal_rope(H, W) if border_mode == "toroidal_rounded" else orig_rope

            for blk in model.blocks:
                attn = blk.attn
                normed = blk.norm1(tokens)
                B, N, C = normed.shape
                qkv = attn.qkv(normed).reshape(B, N, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                q, k = attn.q_norm(q), attn.k_norm(k)

                q_rot_p = apply_rot_embed_cat(q[:, :, npt:], rope_for_patches, half=half).type_as(v)
                k_rot_p = apply_rot_embed_cat(k[:, :, npt:], rope_for_patches, half=half).type_as(v)

                if not fix_special and border_mode == "none":
                    q_full = torch.cat([q[:, :, :npt], q_rot_p], dim=2)
                    k_full = torch.cat([k[:, :, :npt], k_rot_p], dim=2)
                    out = torch.nn.functional.scaled_dot_product_attention(q_full, k_full, v)
                else:
                    scale = attn.scale
                    logits = torch.empty((B, attn.num_heads, N, N), device=x.device, dtype=torch.float32)
                    logits[:, :, :npt, :npt] = torch.matmul(q[:, :, :npt].float(), k[:, :, :npt].float().transpose(-2, -1))
                    if fix_special:
                        logits[:, :, npt:, :npt] = torch.matmul(q[:, :, npt:].float(), k[:, :, :npt].float().transpose(-2, -1))
                        logits[:, :, :npt, npt:] = torch.matmul(q[:, :, :npt].float(), k[:, :, npt:].float().transpose(-2, -1))
                    else:
                        logits[:, :, npt:, :npt] = torch.matmul(q_rot_p.float(), k[:, :, :npt].float().transpose(-2, -1))
                        logits[:, :, :npt, npt:] = torch.matmul(q[:, :, :npt].float(), k_rot_p.float().transpose(-2, -1))
                    logits[:, :, npt:, npt:] = torch.matmul(q_rot_p.float(), k_rot_p.float().transpose(-2, -1))
                    attn_w = (logits * scale).softmax(dim=-1).to(v.dtype)
                    out = torch.matmul(attn_w, v)

                out = out.transpose(1, 2).reshape(B, N, C)
                out = attn.norm(out)
                out = attn.proj(out)
                if blk.gamma_1 is not None:
                    out = blk.gamma_1 * out
                tokens = tokens + out
                x_mlp = blk.mlp(blk.norm2(tokens))
                if blk.gamma_2 is not None:
                    x_mlp = blk.gamma_2 * x_mlp
                tokens = tokens + x_mlp

            normed_final = model.norm(tokens)
            cls_tok = normed_final[:, 0, :]
            patch_toks = normed_final[:, npt:, :]
        return cls_tok.float(), patch_toks.float()

    return model, forward_batch


def summarize_runs(vals, decimals=2):
    import numpy as np

    arr = np.array(vals, dtype=np.float64)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    t_mult = 4.30265 if len(arr) == 3 else 1.96
    ci95 = float(t_mult * sd / math.sqrt(max(len(arr), 1)))
    return {
        "runs": [round(float(v), decimals) for v in vals],
        "mean": round(mean, decimals),
        "sd": round(sd, decimals),
        "ci95_halfwidth": round(ci95, decimals),
    }


def _download_if_missing(url: str, dest: str):
    import subprocess

    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", tmp, url], check=True)
    os.replace(tmp, dest)


# =====================================================================
# Function 1: ADE20K Semantic Segmentation (150-class linear probe, 512px)
# =====================================================================
@app.function(
    image=image,
    gpu="L40S",
    timeout=1800,
    volumes={"/vol": vol},
    env={
        "HF_HOME": "/vol/hf_cache",
        "HF_DATASETS_CACHE": "/vol/hf_datasets",
        "TORCH_HOME": "/vol/torch_cache",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    },
)
def run_ade20k():
    from datasets import load_dataset
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as T

    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    print("[ADE20K] Loading danjacobellis/scene_parse_150 from HF CDN...")
    ds_train_hf = load_dataset("danjacobellis/scene_parse_150", split="train")
    ds_val_hf = load_dataset("danjacobellis/scene_parse_150", split="validation")
    vol.commit()
    print(f"[ADE20K] Loaded train={len(ds_train_hf)}, val={len(ds_val_hf)} ({time.time() - t0:.1f}s)")

    img_tf = T.Compose([
        T.Resize((512, 512), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    class ADEWrap(Dataset):
        def __init__(self, hf_ds, lowres_target: bool = False):
            self.ds = hf_ds
            self.lowres_target = lowres_target

        def __len__(self):
            return len(self.ds)

        def __getitem__(self, idx):
            ex = self.ds[idx]
            img = ex["image"].convert("RGB")
            ann = ex["annotation"].resize((32, 32), resample=Image.NEAREST) if self.lowres_target else ex["annotation"].resize((512, 512), resample=Image.NEAREST)
            # ADE20K labels: 0 = ignore/unlabeled, 1..150 -> 0..149
            mask = np.array(ann, dtype=np.int64) - 1
            mask[mask < 0] = 255
            return img_tf(img), torch.from_numpy(mask)

    train_ds = ADEWrap(ds_train_hf, lowres_target=True)
    val_ds = ADEWrap(ds_val_hf, lowres_target=False)

    _, forward_batch = _make_dinov3_runner(device)
    out_res = {}

    for arm_name, fix_s, bmode in ARMS:
        t_arm = time.time()
        heads, opts, scheds = [], [], []
        n_epochs = 2
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=8, pin_memory=True)

        for seed in [0, 1, 2]:
            torch.manual_seed(seed)
            head = nn.Sequential(
                nn.BatchNorm2d(768, affine=False),
                nn.Conv2d(768, 150, kernel_size=1),
            ).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs * len(train_loader))
            heads.append(head)
            opts.append(opt)
            scheds.append(sched)

        for ep in range(n_epochs):
            for head in heads:
                head.train()
            for imgs, masks in train_loader:
                imgs = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                _, patch = forward_batch(imgs, fix_s, bmode)
                feat = patch.transpose(1, 2).reshape(-1, 768, 32, 32).detach()
                for head, opt, sched in zip(heads, opts, scheds):
                    logits = head(feat)
                    loss = F.cross_entropy(logits, masks, ignore_index=255)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sched.step()

        confs = [torch.zeros((150, 150), dtype=torch.int64, device=device) for _ in range(3)]
        for head in heads:
            head.eval()
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                _, patch = forward_batch(imgs, fix_s, bmode)
                feat = patch.transpose(1, 2).reshape(-1, 768, 32, 32)
                valid = (masks >= 0) & (masks < 150)
                t_flat = masks[valid]
                for i, head in enumerate(heads):
                    logits = F.interpolate(head(feat), size=(512, 512), mode="bilinear", align_corners=False)
                    preds = logits.argmax(dim=1)[valid]
                    idx_flat = t_flat * 150 + preds
                    confs[i] += torch.bincount(idx_flat, minlength=150 * 150).reshape(150, 150)

        mious = []
        for conf in confs:
            c = conf.cpu().numpy().astype(np.float64)
            tp = np.diag(c)
            fp = c.sum(0) - tp
            fn = c.sum(1) - tp
            denom = tp + fp + fn
            mious.append(float(np.mean(tp[denom > 0] / denom[denom > 0])) * 100.0)

        out_res[arm_name] = summarize_runs(mious, 2)
        print(f"  [ADE20K] {arm_name}: {out_res[arm_name]['mean']:.2f} ± {out_res[arm_name]['ci95_halfwidth']:.2f}% ({time.time() - t_arm:.1f}s)")

    return {"ade20k_seg_miou": out_res, "elapsed_s": round(time.time() - t0, 1)}


# =====================================================================
# Function 2: NYUv2 Depth + ROxford-5k + SPair-71k + DAVIS-2017
# =====================================================================
@app.function(
    image=image,
    gpu="L40S",
    timeout=1800,
    volumes={"/vol": vol},
    env={
        "HF_HOME": "/vol/hf_cache",
        "HF_DATASETS_CACHE": "/vol/hf_datasets",
        "TORCH_HOME": "/vol/torch_cache",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    },
)
def run_other_official_benchmarks():
    import glob
    import subprocess
    from datasets import load_dataset
    import numpy as np
    from PIL import Image
    from skimage.morphology import binary_dilation, disk
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as T

    t0 = time.time()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True

    _, forward_batch = _make_dinov3_runner(device)
    results = {}

    mean_t = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    # -----------------------------------------------------------------
    # 1. NYUv2 Monocular Depth Estimation (795 train / 654 val via HF)
    # -----------------------------------------------------------------
    print("\n=== [1/4] NYUv2 Monocular Depth Estimation ===")
    nyu_tr_hf = load_dataset("tanganke/nyuv2", split="train").with_format("torch")
    nyu_va_hf = load_dataset("tanganke/nyuv2", split="val").with_format("torch")
    vol.commit()

    def load_nyu_split(hf_split):
        imgs = torch.stack([ex["image"] for ex in hf_split]).float()  # (N, 3, 288, 384)
        deps = torch.stack([ex["depth"].squeeze(0) for ex in hf_split]).float()  # (N, 288, 384)
        # Check range of images (if [0, 255] rescale to [0, 1]; if already ImageNet-normalized keep)
        imin, imax = float(imgs.min()), float(imgs.max())
        if imax > 2.0:
            imgs = imgs / 255.0
            imgs = (imgs - mean_t) / std_t
        elif imin >= -0.01 and imax <= 1.01:
            imgs = (imgs - mean_t) / std_t
        # Upsample images to 480x640 (30x40 patches, matching standard DINOv3 eval)
        imgs_up = F.interpolate(imgs, size=(480, 640), mode="bicubic", align_corners=False)
        deps_up = F.interpolate(deps.unsqueeze(1), size=(480, 640), mode="nearest").squeeze(1)
        return imgs_up, deps_up, (imin, imax, float(deps.min()), float(deps.max()))

    X_nyu_tr, D_nyu_tr, stats_tr = load_nyu_split(nyu_tr_hf)
    X_nyu_te, D_nyu_te, stats_te = load_nyu_split(nyu_va_hf)
    print(f"  NYUv2 loaded: train={len(X_nyu_tr)}, val={len(X_nyu_te)}, raw_stats={stats_tr}")

    eigen_mask = torch.zeros((480, 640), dtype=torch.bool, device=device)
    eigen_mask[45:471, 41:601] = True
    bins = torch.linspace(0.001, 10.0, 256, device=device).view(1, 256, 1, 1)

    nyu_res = {}
    for arm_name, fix_s, bmode in ARMS:
        def extract_nyu(X_all):
            feats = []
            for i in range(0, len(X_all), 32):
                xb = X_all[i : i + 32].to(device)
                _, patch = forward_batch(xb, fix_s, bmode)
                feats.append(patch.transpose(1, 2).reshape(-1, 768, 30, 40).half().cpu())
            return torch.cat(feats, dim=0)

        F_tr = extract_nyu(X_nyu_tr)
        F_te = extract_nyu(X_nyu_te)

        rmses = []
        for seed in [0, 1, 2]:
            torch.manual_seed(seed)
            g = torch.Generator().manual_seed(seed)
            head = nn.Sequential(
                nn.BatchNorm2d(768, affine=False),
                nn.Conv2d(768, 256, kernel_size=1),
            ).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=1e-4)
            n_ep = 25
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep * math.ceil(len(F_tr) / 32))
            head.train()
            for ep in range(n_ep):
                perm = torch.randperm(len(F_tr), generator=g)
                for i in range(0, len(F_tr), 32):
                    idx = perm[i : i + 32]
                    fb = F_tr[idx].float().to(device)
                    db = D_nyu_tr[idx].to(device)
                    pred_lr = (head(fb).softmax(dim=1) * bins).sum(dim=1, keepdim=True)
                    pred = F.interpolate(pred_lr, size=(480, 640), mode="bilinear", align_corners=False).squeeze(1)
                    valid = (db > 0.001) & (db < 10.0)
                    diff = pred[valid] - db[valid]
                    loss = torch.sqrt((diff ** 2).mean() + 1e-6) + 0.1 * diff.abs().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sched.step()

            head.eval()
            sq_errs = []
            with torch.no_grad():
                for i in range(0, len(F_te), 32):
                    fb = F_te[i : i + 32].float().to(device)
                    db = D_nyu_te[i : i + 32].to(device)
                    pred_lr = (head(fb).softmax(dim=1) * bins).sum(dim=1, keepdim=True)
                    pred = F.interpolate(pred_lr, size=(480, 640), mode="bilinear", align_corners=False).squeeze(1)
                    for b in range(len(fb)):
                        m = eigen_mask & (db[b] > 0.001) & (db[b] < 10.0)
                        rmse_img = torch.sqrt(((pred[b][m] - db[b][m]) ** 2).mean()).item()
                        sq_errs.append(rmse_img)
            rmses.append(float(np.mean(sq_errs)))

        nyu_res[arm_name] = summarize_runs(rmses, 3)
        print(f"  [NYUv2] {arm_name}: RMSE = {nyu_res[arm_name]['mean']:.3f} ± {nyu_res[arm_name]['ci95_halfwidth']:.3f}")
    results["nyuv2_depth_rmse"] = nyu_res
    del X_nyu_tr, X_nyu_te, D_nyu_tr, D_nyu_te

    # -----------------------------------------------------------------
    # 2. ROxford-5k Image Retrieval (Hard & Medium mAP via HF CDN)
    # -----------------------------------------------------------------
    print("\n=== [2/4] ROxford-5k Image Retrieval ===")
    ox_db_hf = load_dataset("vikhyatk/revisitop", "roxford5k", split="imlist")
    ox_q_hf = load_dataset("vikhyatk/revisitop", "roxford5k", split="qimlist")
    vol.commit()
    print(f"  ROxford-5k loaded: db={len(ox_db_hf)}, queries={len(ox_q_hf)}")

    ox_tf = T.Compose([
        T.Resize((512, 512), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    def compute_ap(ranks_pos):
        if len(ranks_pos) == 0:
            return 0.0
        old_recall, old_precision, ap = 0.0, 1.0, 0.0
        for j, r in enumerate(ranks_pos):
            precision = (j + 1.0) / (r + 1.0)
            recall = (j + 1.0) / len(ranks_pos)
            ap += (recall - old_recall) * ((old_precision + precision) / 2.0)
            old_recall, old_precision = recall, precision
        return ap

    q_tensors = []
    q_meta = []
    for ex in ox_q_hf:
        img = ex["image"].convert("RGB")
        bbx = ex["bbx"]
        if bbx is not None and len(bbx) == 4:
            img = img.crop((bbx[0], bbx[1], bbx[2], bbx[3]))
        q_tensors.append(ox_tf(img))
        q_meta.append({"easy": ex["easy"], "hard": ex["hard"], "junk": ex["junk"]})
    Q_all = torch.stack(q_tensors)

    class OxDBWrap(Dataset):
        def __len__(self):
            return len(ox_db_hf)

        def __getitem__(self, idx):
            return ox_tf(ox_db_hf[idx]["image"].convert("RGB"))

    db_loader = DataLoader(OxDBWrap(), batch_size=64, shuffle=False, num_workers=8, pin_memory=True)

    def eval_roxford_map(ranks, protocol="hard"):
        aps = []
        for qi, m in enumerate(q_meta):
            if protocol == "hard":
                pos = np.array(m["hard"], dtype=np.int64)
                junk = np.concatenate([m["junk"], m["easy"]]).astype(np.int64)
            else:
                pos = np.concatenate([m["easy"], m["hard"]]).astype(np.int64)
                junk = np.array(m["junk"], dtype=np.int64)
            if len(pos) == 0:
                continue
            r_list = ranks[:, qi]
            r_clean = r_list[~np.isin(r_list, junk)]
            pos_positions = np.where(np.isin(r_clean, pos))[0]
            aps.append(compute_ap(pos_positions))
        return np.array(aps, dtype=np.float64) * 100.0

    rox_hard_res, rox_med_res = {}, {}
    for arm_name, fix_s, bmode in ARMS:
        db_vecs = []
        for xb in db_loader:
            cls, _ = forward_batch(xb.to(device, non_blocking=True), fix_s, bmode)
            db_vecs.append(F.normalize(cls, dim=-1).cpu())
        DB = torch.cat(db_vecs, dim=0)

        q_vecs = []
        for i in range(0, len(Q_all), 32):
            cls, _ = forward_batch(Q_all[i : i + 32].to(device), fix_s, bmode)
            q_vecs.append(F.normalize(cls, dim=-1).cpu())
        Q = torch.cat(q_vecs, dim=0)

        scores = (DB @ Q.T).numpy()
        ranks = np.argsort(-scores, axis=0)
        aps_hard = eval_roxford_map(ranks, "hard")
        aps_med = eval_roxford_map(ranks, "medium")

        rng = np.random.RandomState(42)
        perm_q = rng.permutation(len(aps_hard))
        folds_h = [float(aps_hard[perm_q[k::3]].mean()) for k in range(3)]
        folds_m = [float(aps_med[perm_q[k::3]].mean()) for k in range(3)]
        rox_hard_res[arm_name] = {**summarize_runs(folds_h, 2), "full_map": round(float(aps_hard.mean()), 2)}
        rox_med_res[arm_name] = {**summarize_runs(folds_m, 2), "full_map": round(float(aps_med.mean()), 2)}
        print(f"  [ROxford-5k] {arm_name}: Hard mAP = {rox_hard_res[arm_name]['full_map']:.2f}%, Med = {rox_med_res[arm_name]['full_map']:.2f}%")

    results["roxford_hard_map"] = rox_hard_res
    results["roxford_medium_map"] = rox_med_res

    # -----------------------------------------------------------------
    # 3. SPair-71k Semantic Keypoint Correspondence (test split, PCK@0.1)
    # -----------------------------------------------------------------
    print("\n=== [3/4] SPair-71k Semantic Correspondence ===")
    spair_root = "/vol/bench_data/spair71k"
    spair_dir = os.path.join(spair_root, "SPair-71k")
    if not os.path.exists(os.path.join(spair_dir, "PairAnnotation", "test")):
        tar_path = os.path.join(spair_root, "SPair-71k.tar.gz")
        _download_if_missing("http://cvlab.postech.ac.kr/research/SPair-71k/data/SPair-71k.tar.gz", tar_path)
        os.makedirs(spair_root, exist_ok=True)
        subprocess.run(["tar", "-xzf", tar_path, "-C", spair_root], check=True)
        vol.commit()

    ann_files = sorted(glob.glob(os.path.join(spair_dir, "PairAnnotation", "test", "*.json")))
    pairs = []
    unique_imgs = {}
    for af in ann_files:
        with open(af, "r") as f:
            d = json.load(f)
        cat = d["category"]
        src_path = os.path.join(spair_dir, "JPEGImages", cat, d["src_imname"])
        trg_path = os.path.join(spair_dir, "JPEGImages", cat, d["trg_imname"])
        if src_path not in unique_imgs:
            unique_imgs[src_path] = len(unique_imgs)
        if trg_path not in unique_imgs:
            unique_imgs[trg_path] = len(unique_imgs)
        pairs.append({
            "src_idx": unique_imgs[src_path],
            "trg_idx": unique_imgs[trg_path],
            "src_imsize": d["src_imsize"],
            "trg_imsize": d["trg_imsize"],
            "trg_bndbox": d["trg_bndbox"],
            "src_kps": d["src_kps"],
            "trg_kps": d["trg_kps"],
        })
    img_paths_list = [None] * len(unique_imgs)
    for p, idx in unique_imgs.items():
        img_paths_list[idx] = p
    print(f"  SPair-71k loaded: {len(pairs)} test pairs, {len(img_paths_list)} unique images")

    spair_tf = T.Compose([
        T.Resize((512, 512), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    class SPairImgs(Dataset):
        def __len__(self):
            return len(img_paths_list)

        def __getitem__(self, idx):
            return spair_tf(Image.open(img_paths_list[idx]).convert("RGB"))

    spair_loader = DataLoader(SPairImgs(), batch_size=64, shuffle=False, num_workers=8, pin_memory=True)

    spair_res = {}
    for arm_name, fix_s, bmode in ARMS:
        feats_list = []
        for xb in spair_loader:
            _, patch = forward_batch(xb.to(device, non_blocking=True), fix_s, bmode)
            feats_list.append(F.normalize(patch, dim=-1).half().cpu())
        F_all = torch.cat(feats_list, dim=0)

        pair_correct = np.zeros(len(pairs), dtype=np.int64)
        pair_total = np.zeros(len(pairs), dtype=np.int64)

        for pi, pr in enumerate(pairs):
            src_f = F_all[pr["src_idx"]].float().to(device)
            trg_f = F_all[pr["trg_idx"]].float().to(device)
            src_w, src_h = pr["src_imsize"][0], pr["src_imsize"][1]
            trg_w, trg_h = pr["trg_imsize"][0], pr["trg_imsize"][1]
            bx1, by1, bx2, by2 = pr["trg_bndbox"]
            thresh = 0.1 * max(bx2 - bx1, by2 - by1)

            skps, tkps = pr["src_kps"], pr["trg_kps"]
            if not skps:
                continue
            s_cols = [min(31, max(0, int(kp[0] / src_w * 32.0))) for kp in skps]
            s_rows = [min(31, max(0, int(kp[1] / src_h * 32.0))) for kp in skps]
            s_flat = torch.tensor([r * 32 + c for r, c in zip(s_rows, s_cols)], device=device)
            sim = src_f[s_flat] @ trg_f.T
            best = sim.argmax(dim=-1).cpu().numpy()
            pred_x = ((best % 32) + 0.5) / 32.0 * trg_w
            pred_y = ((best // 32) + 0.5) / 32.0 * trg_h

            corr = sum(
                1 for k in range(len(skps))
                if math.hypot(pred_x[k] - tkps[k][0], pred_y[k] - tkps[k][1]) <= thresh
            )
            pair_correct[pi] = corr
            pair_total[pi] = len(skps)

        full_pck = float(pair_correct.sum() / max(pair_total.sum(), 1)) * 100.0
        rng = np.random.RandomState(42)
        perm_p = rng.permutation(len(pairs))
        fold_pcks = [
            float(pair_correct[perm_p[k::3]].sum() / max(pair_total[perm_p[k::3]].sum(), 1)) * 100.0
            for k in range(3)
        ]
        spair_res[arm_name] = {**summarize_runs(fold_pcks, 2), "full_pck": round(full_pck, 2)}
        print(f"  [SPair-71k] {arm_name}: PCK@0.1 = {full_pck:.2f}% (3-fold {spair_res[arm_name]['mean']:.2f} ± {spair_res[arm_name]['ci95_halfwidth']:.2f}%)")
    results["spair71k_pck01"] = spair_res

    # -----------------------------------------------------------------
    # 4. DAVIS-2017 Video Object Segmentation (zero-shot label prop, J&F)
    # -----------------------------------------------------------------
    print("\n=== [4/4] DAVIS-2017 Video Object Segmentation ===")
    davis_root = "/vol/bench_data/davis2017"
    davis_dir = os.path.join(davis_root, "DAVIS")
    if not os.path.exists(os.path.join(davis_dir, "ImageSets", "2017", "val.txt")):
        zip_path = os.path.join(davis_root, "DAVIS-2017-trainval-480p.zip")
        _download_if_missing("https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip", zip_path)
        os.makedirs(davis_root, exist_ok=True)
        subprocess.run(["unzip", "-q", "-o", zip_path, "-d", davis_root], check=True)
        vol.commit()

    with open(os.path.join(davis_dir, "ImageSets", "2017", "val.txt")) as f:
        val_seqs = [line.strip() for line in f if line.strip()]
    print(f"  DAVIS-2017 loaded: {len(val_seqs)} val sequences")

    _disk_cache = {}
    def eval_j_and_f(pred_mask, gt_mask):
        inter = np.logical_and(pred_mask, gt_mask).sum()
        union = np.logical_or(pred_mask, gt_mask).sum()
        j_score = 1.0 if union == 0 else float(inter) / float(union)

        def seg2bmap(seg):
            seg = seg.astype(bool)
            bmap = np.zeros_like(seg)
            bmap[:-1, :] |= seg[:-1, :] != seg[1:, :]
            bmap[1:, :] |= seg[:-1, :] != seg[1:, :]
            bmap[:, :-1] |= seg[:, :-1] != seg[:, 1:]
            bmap[:, 1:] |= seg[:, :-1] != seg[:, 1:]
            return bmap

        pred_b, gt_b = seg2bmap(pred_mask), seg2bmap(gt_mask)
        if not pred_b.any() and not gt_b.any():
            f_score = 1.0
        elif not pred_b.any() or not gt_b.any():
            f_score = 0.0
        else:
            bound_pix = max(1, int(np.ceil(0.008 * math.hypot(gt_mask.shape[0], gt_mask.shape[1]))))
            if bound_pix not in _disk_cache:
                k = torch.from_numpy(disk(bound_pix).astype(np.float32)).to(device).unsqueeze(0).unsqueeze(0)
                _disk_cache[bound_pix] = k
            k = _disk_cache[bound_pix]
            pair_t = torch.from_numpy(np.stack([gt_b, pred_b]).astype(np.float32)).to(device).unsqueeze(1)
            dil_t = (F.conv2d(pair_t, k, padding=bound_pix) > 0).squeeze(1)
            gt_dil = dil_t[0].cpu().numpy()
            pred_dil = dil_t[1].cpu().numpy()
            fg_match = np.logical_and(pred_b, gt_dil).sum()
            bg_match = np.logical_and(gt_b, pred_dil).sum()
            prec = fg_match / max(pred_b.sum(), 1)
            rec = bg_match / max(gt_b.sum(), 1)
            f_score = 0.0 if (prec + rec) == 0 else 2.0 * prec * rec / (prec + rec)
        return j_score, f_score

    FH, FW = 480, 864
    GH, GW = FH // 16, FW // 16
    gy, gx = torch.meshgrid(torch.arange(GH, device=device), torch.arange(GW, device=device), indexing="ij")
    coords_davis = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1).float()
    local_mask = torch.cdist(coords_davis, coords_davis, p=2) <= 12.0

    davis_tf = T.Compose([
        T.Resize((FH, FW), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    davis_res = {}
    for arm_name, fix_s, bmode in ARMS:
        seq_jf_scores = []
        for seq in val_seqs:
            img_paths = sorted(glob.glob(os.path.join(davis_dir, "JPEGImages", "480p", seq, "*.jpg")))
            ann_paths = sorted(glob.glob(os.path.join(davis_dir, "Annotations", "480p", seq, "*.png")))
            T_frames = len(img_paths)

            imgs_seq = torch.stack([davis_tf(Image.open(p).convert("RGB")) for p in img_paths])
            feats_seq = []
            for i in range(0, T_frames, 16):
                _, patch = forward_batch(imgs_seq[i : i + 16].to(device), fix_s, bmode)
                feats_seq.append(F.normalize(patch, dim=-1))
            feats_seq = torch.cat(feats_seq, dim=0)

            ann0_pil = Image.open(ann_paths[0])
            orig_w, orig_h = ann0_pil.size
            n_objs = int(np.array(ann0_pil, dtype=np.int64).max())
            C_cls = n_objs + 1
            ann0_small = np.array(ann0_pil.resize((GW, GH), resample=Image.NEAREST), dtype=np.int64)
            mask0_oh = F.one_hot(torch.from_numpy(ann0_small).to(device), num_classes=C_cls).float().reshape(GH * GW, C_cls)

            queue_feats = [feats_seq[0]]
            queue_masks = [mask0_oh]
            obj_j = [[] for _ in range(n_objs)]
            obj_f = [[] for _ in range(n_objs)]

            for t in range(1, T_frames):
                f_cur = feats_seq[t]
                ctx_f = torch.cat(queue_feats, dim=0)
                ctx_m = torch.cat(queue_masks, dim=0)
                Q_len = len(queue_feats)

                sim = (f_cur @ ctx_f.T).masked_fill(~local_mask.repeat(1, Q_len), -1e9)
                top_vals, top_idx = torch.topk(sim, k=5, dim=-1)
                weights = (top_vals / 0.07).softmax(dim=-1)
                pred_oh = (weights.unsqueeze(-1) * ctx_m[top_idx]).sum(dim=1)

                if len(queue_feats) >= 7:
                    queue_feats.pop(1)
                    queue_masks.pop(1)
                queue_feats.append(f_cur)
                queue_masks.append(pred_oh)

                if t == T_frames - 1:
                    continue
                pred_up = F.interpolate(
                    pred_oh.T.reshape(1, C_cls, GH, GW),
                    size=(orig_h, orig_w),
                    mode="bilinear",
                    align_corners=False,
                ).argmax(dim=1)[0].cpu().numpy()
                gt_np = np.array(Image.open(ann_paths[t]), dtype=np.int64)
                for oid in range(1, n_objs + 1):
                    j_s, f_s = eval_j_and_f(pred_up == oid, gt_np == oid)
                    obj_j[oid - 1].append(j_s)
                    obj_f[oid - 1].append(f_s)

            for oid in range(n_objs):
                seq_jf_scores.append(0.5 * (float(np.mean(obj_j[oid])) + float(np.mean(obj_f[oid]))) * 100.0)

        arr_jf = np.array(seq_jf_scores, dtype=np.float64)
        full_jf = float(arr_jf.mean())
        rng = np.random.RandomState(42)
        perm_d = rng.permutation(len(arr_jf))
        folds_d = [float(arr_jf[perm_d[k::3]].mean()) for k in range(3)]
        davis_res[arm_name] = {**summarize_runs(folds_d, 2), "full_jf": round(full_jf, 2), "n_objects": len(arr_jf)}
        print(f"  [DAVIS-2017] {arm_name}: J&F = {full_jf:.2f}% (3-fold {davis_res[arm_name]['mean']:.2f} ± {davis_res[arm_name]['ci95_halfwidth']:.2f}%)")

    results["davis2017_jf"] = davis_res
    results["elapsed_s"] = round(time.time() - t0, 1)
    return results


@app.local_entrypoint()
def main(only_other: bool = False, only_ade20k: bool = False):
    t0 = time.time()
    out_path = os.path.join("results", "official_dinov3_benchmarks_vitb16.json")
    os.makedirs("results", exist_ok=True)
    existing = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            existing = json.load(f)

    if only_ade20k:
        res_ade = run_ade20k.remote()
        res_other = existing
    elif only_other:
        res_other = run_other_official_benchmarks.remote()
        res_ade = {"ade20k_seg_miou": existing.get("ade20k_seg_miou")}
    else:
        h_ade = run_ade20k.spawn()
        h_other = run_other_official_benchmarks.spawn()
        res_ade = h_ade.get()
        res_other = h_other.get()

    out = {
        "model": "vit_base_patch16_dinov3.lvd1689m",
        "arms": {"before": "baseline", "after": "both_toroidal (un-rotated special tokens + toroidal 2D RoPE)"},
        "ade20k_seg_miou": res_ade.get("ade20k_seg_miou"),
        "nyuv2_depth_rmse": res_other.get("nyuv2_depth_rmse"),
        "davis2017_jf": res_other.get("davis2017_jf"),
        "spair71k_pck01": res_other.get("spair71k_pck01"),
        "roxford_hard_map": res_other.get("roxford_hard_map"),
        "roxford_medium_map": res_other.get("roxford_medium_map"),
        "wall_elapsed_s": round(time.time() - t0, 1),
    }

    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_path} ({out['wall_elapsed_s']:.1f}s)")
    print(json.dumps(out, indent=2))
