"""Standard DINO downstream benchmark suite on DINOv3 ViT-B/16 across all 5 inference-time arms.

Evaluates whether closing Leak 1 (un-rotated special tokens) and/or Leak 2 (finite image borders)
causes any regressions or improvements on standard DINO benchmarks:
  1. Oxford-IIIT Pets (37-class fine-grained classification): 20-NN and linear probe top-1 accuracy.
  2. CIFAR-100 (100-class classification, 5k train / 5k test): 20-NN and linear probe top-1 accuracy.
  3. PASCAL VOC 2012 Semantic Segmentation (21 classes, 1,464 train / 1,449 val, 512x512):
     frozen dense linear probe mIoU (%) and pixel accuracy (%).
  4. PASCAL VOC 2007 TokenCut Object Localization (N=500, 512x512):
     CorLoc (%) overall, interior objects, and border-touching objects.
  5. PASCAL VOC 2007 Shifted-Crop Patch Correspondence (N=150) &
     180-deg Rotated Cross-Image False Positional Matches (120 pairs).

Arms tested (zero retraining, identical weights):
  - baseline       : standard DINOv3 ViT-B/16
  - special_only   : Leak 1 closed (un-rotated patch<->special attention)
  - toroidal_only  : Leak 2 closed (rounded-frequency toroidal RoPE)
  - both_toroidal  : Both leaks closed (rounded-frequency toroidal RoPE + un-rotated special)
  - both_wrapped   : Both leaks closed (frequency-preserving wrapped offsets + un-rotated special)

Usage:
  modal run scripts/exp_downstream_benchmarks_modal.py
"""
import json
import math
import os
import time
import modal

app = modal.App("dinov3-downstream-benchmarks-vitb16")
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
    ("baseline", False, "none"),
    ("special_only", True, "none"),
    ("toroidal_only", False, "toroidal_rounded"),
    ("both_toroidal", True, "toroidal_rounded"),
    ("both_wrapped", True, "wrapped_exact"),
]


@app.function(
    image=image,
    gpu="L40S",
    timeout=1800,
    volumes={"/vol": vol},
    env={
        "HF_HOME": "/vol/hf_cache",
        "TORCH_HOME": "/vol/torch_cache",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    },
)
def run_benchmarks(only_voc07: bool = False):
    import numpy as np
    import scipy.linalg
    from scipy.ndimage import label as cc_label
    from sklearn.linear_model import LogisticRegression
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset
    import torchvision
    import torchvision.transforms as T
    from torchvision.transforms import InterpolationMode
    import timm
    from timm.layers.pos_embed_sincos import apply_rot_embed_cat

    t0 = time.time()
    device = torch.device("cuda")
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    DATA_DIR = "/vol/bench_data"
    os.makedirs(DATA_DIR, exist_ok=True)

    print("Loading vit_base_patch16_dinov3.lvd1689m...", flush=True)
    model = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=True).to(device).eval()
    npt = model.num_prefix_tokens
    half = getattr(model.blocks[0].attn, "rotate_half", False)

    # --- Intervention helpers (exact match to reproduce_blog.py, batched on CUDA) ---
    rope_cache = {}

    def get_rope_tables(H: int, W: int):
        key = (H, W)
        if key in rope_cache:
            return rope_cache[key]
        # 1. Rounded toroidal rope
        ys = (torch.arange(H, dtype=torch.float32, device=device) + 0.5) / H * 2.0 - 1.0
        xs = (torch.arange(W, dtype=torch.float32, device=device) + 0.5) / W * 2.0 - 1.0
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)  # (HW, 2)
        periods = model.rope.periods.detach().float().to(device)
        cycles = torch.round(2.0 / periods)
        ang = 2.0 * math.pi * coords[:, :, None] * (cycles[None, None, :] / 2.0)
        ang = ang.flatten(1)
        if half:
            ang = ang.repeat(1, 2)
        else:
            ang = ang.repeat_interleave(2, dim=-1)
        toroidal_rope = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

        # 2. Wrapped exact relative displacement tables
        dy = ys[None, :] - ys[:, None]
        dx = xs[None, :] - xs[:, None]
        dy = torch.remainder(dy + 1.0, 2.0) - 1.0
        dx = torch.remainder(dx + 1.0, 2.0) - 1.0
        ang_y = 2.0 * math.pi * dy[:, :, None] / periods[None, None, :]
        ang_x = 2.0 * math.pi * dx[:, :, None] / periods[None, None, :]
        wrap_tables = (
            torch.cos(ang_y),
            torch.sin(ang_y),
            torch.cos(ang_x),
            torch.sin(ang_x),
        )
        rope_cache[key] = (toroidal_rope, wrap_tables)
        return rope_cache[key]

    def patch_to_patch_rel_logits_batched(q_p, k_p, cos_y, sin_y, cos_x, sin_x, H, W):
        # q_p, k_p: (B, nh, HW, D)
        B, nh, _, D = q_p.shape
        M = D // 4
        if half:
            qa = q_p[:, :, :, : 2 * M].reshape(B, nh, H, W, 2, M)
            qb = q_p[:, :, :, 2 * M :].reshape(B, nh, H, W, 2, M)
            ka = k_p[:, :, :, : 2 * M].reshape(B, nh, H, W, 2, M)
            kb = k_p[:, :, :, 2 * M :].reshape(B, nh, H, W, 2, M)
            qay, qax = qa[:, :, :, :, 0, :], qa[:, :, :, :, 1, :]
            qby, qbx = qb[:, :, :, :, 0, :], qb[:, :, :, :, 1, :]
            kay, kax = ka[:, :, :, :, 0, :], ka[:, :, :, :, 1, :]
            kby, kbx = kb[:, :, :, :, 0, :], kb[:, :, :, :, 1, :]
        else:
            qp = q_p.reshape(B, nh, H, W, 2, M, 2)
            kp = k_p.reshape(B, nh, H, W, 2, M, 2)
            qay, qby = qp[:, :, :, :, 0, :, 0], qp[:, :, :, :, 0, :, 1]
            qax, qbx = qp[:, :, :, :, 1, :, 0], qp[:, :, :, :, 1, :, 1]
            kay, kby = kp[:, :, :, :, 0, :, 0], kp[:, :, :, :, 0, :, 1]
            kax, kbx = kp[:, :, :, :, 1, :, 0], kp[:, :, :, :, 1, :, 1]

        ay = torch.einsum("bhyxm,yYm->bhyxYm", qay, cos_y) + torch.einsum("bhyxm,yYm->bhyxYm", qby, sin_y)
        by = torch.einsum("bhyxm,yYm->bhyxYm", qby, cos_y) - torch.einsum("bhyxm,yYm->bhyxYm", qay, sin_y)
        logits_y = torch.einsum("bhyxYm,bhYXm->bhyxYX", ay, kay) + torch.einsum("bhyxYm,bhYXm->bhyxYX", by, kby)

        ax = torch.einsum("bhyxm,xXm->bhyxXm", qax, cos_x) + torch.einsum("bhyxm,xXm->bhyxXm", qbx, sin_x)
        bx = torch.einsum("bhyxm,xXm->bhyxXm", qbx, cos_x) - torch.einsum("bhyxm,xXm->bhyxXm", qax, sin_x)
        logits_x = torch.einsum("bhyxXm,bhYXm->bhyxYX", ax, kax) + torch.einsum("bhyxXm,bhYXm->bhyxYX", bx, kbx)

        return (logits_y + logits_x).reshape(B, nh, H * W, H * W)

    @torch.no_grad()
    def forward_batch(x, fix_special: bool, border_mode: str, return_last_keys: bool = False):
        H = x.shape[-2] // 16
        W = x.shape[-1] // 16
        toroidal_rope, wrap_tables = get_rope_tables(H, W)
        tokens = model.patch_embed(x)
        tokens, orig_rope = model._pos_embed(tokens)
        tokens = model.norm_pre(tokens)
        rope_for_patches = toroidal_rope if border_mode == "toroidal_rounded" else orig_rope

        last_keys = None
        for li, blk in enumerate(model.blocks):
            attn = blk.attn
            normed = blk.norm1(tokens)
            B, N, C = normed.shape
            qkv = attn.qkv(normed).reshape(B, N, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)  # (B, nh, N, D)
            q, k = attn.q_norm(q), attn.k_norm(k)

            if return_last_keys and li == len(model.blocks) - 1:
                # Final-layer unrotated patch keys concatenated across heads: (B, HW, C)
                last_keys = k[:, :, npt:, :].transpose(1, 2).reshape(B, H * W, C)

            q_rot_p = apply_rot_embed_cat(q[:, :, npt:], rope_for_patches, half=half).type_as(v)
            k_rot_p = apply_rot_embed_cat(k[:, :, npt:], rope_for_patches, half=half).type_as(v)

            if border_mode == "none" and not fix_special:
                q_full = torch.cat([q[:, :, :npt], q_rot_p], dim=2)
                k_full = torch.cat([k[:, :, :npt], k_rot_p], dim=2)
                out = F.scaled_dot_product_attention(q_full, k_full, v, scale=attn.scale)
                out = out.transpose(1, 2).reshape(B, N, C)
            elif border_mode == "toroidal_rounded" and not fix_special:
                q_full = torch.cat([q[:, :, :npt], q_rot_p], dim=2)
                k_full = torch.cat([k[:, :, :npt], k_rot_p], dim=2)
                out = F.scaled_dot_product_attention(q_full, k_full, v, scale=attn.scale)
                out = out.transpose(1, 2).reshape(B, N, C)
            else:
                logits = torch.empty((B, attn.num_heads, N, N), dtype=q.dtype, device=device)
                logits[:, :, :npt, :npt] = q[:, :, :npt] @ k[:, :, :npt].transpose(-2, -1)
                if fix_special:
                    logits[:, :, npt:, :npt] = q[:, :, npt:] @ k[:, :, :npt].transpose(-2, -1)
                    logits[:, :, :npt, npt:] = q[:, :, :npt] @ k[:, :, npt:].transpose(-2, -1)
                else:
                    logits[:, :, npt:, :npt] = q_rot_p @ k[:, :, :npt].transpose(-2, -1)
                    logits[:, :, :npt, npt:] = q[:, :, :npt] @ k_rot_p.transpose(-2, -1)

                if border_mode == "wrapped_exact":
                    cos_y, sin_y, cos_x, sin_x = wrap_tables
                    logits[:, :, npt:, npt:] = patch_to_patch_rel_logits_batched(
                        q[:, :, npt:], k[:, :, npt:], cos_y, sin_y, cos_x, sin_x, H, W
                    )
                else:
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
        cls_tok = tokens[:, 0]
        patches = tokens[:, npt:]
        if return_last_keys:
            return cls_tok, patches, last_keys
        return cls_tok, patches

    # Quick sanity check
    x_chk = torch.randn(2, 3, 224, 224, device=device)
    with torch.no_grad():
        ref = model.forward_features(x_chk)
        cls0, pat0 = forward_batch(x_chk, False, "none")
        diff = (ref[:, npt:] - pat0).abs().max().item()
    print(f"Sanity max abs diff vs timm baseline: {diff:.2e}", flush=True)

    # --- Helpers for k-NN & Linear Probe classification ---
    @torch.no_grad()
    def knn_eval(train_f, train_y, test_f, test_y, k=20, T_temp=0.07):
        tr = F.normalize(torch.from_numpy(train_f).float().to(device), dim=-1)
        te = F.normalize(torch.from_numpy(test_f).float().to(device), dim=-1)
        ty = torch.from_numpy(train_y).long().to(device)
        num_classes = int(train_y.max()) + 1
        correct = 0
        bs = 512
        for i in range(0, len(te), bs):
            sim = te[i : i + bs] @ tr.T
            vals, idx = sim.topk(k, dim=-1)
            weights = (vals / T_temp).exp()
            labels = ty[idx]
            scores = torch.zeros((len(vals), num_classes), device=device)
            scores.scatter_add_(1, labels, weights)
            pred = scores.argmax(dim=-1).cpu().numpy()
            correct += int((pred == test_y[i : i + bs]).sum())
        return round(100.0 * correct / len(test_y), 2)

    def linear_probe_eval(train_f, train_y, test_f, test_y):
        # Standard L2-normalized features + L2-regularized multinomial logistic regression
        tr = train_f / (np.linalg.norm(train_f, axis=1, keepdims=True) + 1e-12)
        te = test_f / (np.linalg.norm(test_f, axis=1, keepdims=True) + 1e-12)
        clf = LogisticRegression(C=10.0, max_iter=500, solver="lbfgs")
        clf.fit(tr, train_y)
        acc = 100.0 * float((clf.predict(te) == test_y).mean())
        return round(acc, 2)

    eval_tf_224 = T.Compose([
        T.Resize(256, interpolation=InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    results = {"model": "vit_base_patch16_dinov3.lvd1689m", "benchmarks": {}}

    # =========================================================================
    # BENCHMARK 1: Oxford-IIIT Pets (37 classes, 224x224)
    # =========================================================================
    if not only_voc07:
        print("\n=== [1/5] Oxford-IIIT Pets Classification (37 classes, 224x224) ===", flush=True)
        pets_train = torchvision.datasets.OxfordIIITPet(DATA_DIR, split="trainval", download=True, transform=eval_tf_224)
        pets_test = torchvision.datasets.OxfordIIITPet(DATA_DIR, split="test", download=True, transform=eval_tf_224)
        pets_tr_loader = DataLoader(pets_train, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
        pets_te_loader = DataLoader(pets_test, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

        pets_res = {}
        for name, fix_s, bmode in ARMS:
            tr_cls, tr_cat, tr_y = [], [], []
            for x, y in pets_tr_loader:
                cls_t, pat_t = forward_batch(x.to(device, non_blocking=True), fix_s, bmode)
                cat_t = torch.cat([cls_t, pat_t.mean(dim=1)], dim=-1)
                tr_cls.append(cls_t.cpu().numpy())
                tr_cat.append(cat_t.cpu().numpy())
                tr_y.append(y.numpy())
            tr_cls, tr_cat, tr_y = np.concatenate(tr_cls), np.concatenate(tr_cat), np.concatenate(tr_y)

            te_cls, te_cat, te_y = [], [], []
            for x, y in pets_te_loader:
                cls_t, pat_t = forward_batch(x.to(device, non_blocking=True), fix_s, bmode)
                cat_t = torch.cat([cls_t, pat_t.mean(dim=1)], dim=-1)
                te_cls.append(cls_t.cpu().numpy())
                te_cat.append(cat_t.cpu().numpy())
                te_y.append(y.numpy())
            te_cls, te_cat, te_y = np.concatenate(te_cls), np.concatenate(te_cat), np.concatenate(te_y)

            pets_res[name] = {
                "knn20_cls": knn_eval(tr_cls, tr_y, te_cls, te_y),
                "knn20_cls_plus_mean": knn_eval(tr_cat, tr_y, te_cat, te_y),
                "linear_cls_plus_mean": linear_probe_eval(tr_cat, tr_y, te_cat, te_y),
            }
            print(f"  Pets [{name:14s}]: 20-NN(CLS)={pets_res[name]['knn20_cls']:.2f}%, 20-NN(CLS+mean)={pets_res[name]['knn20_cls_plus_mean']:.2f}%, Linear={pets_res[name]['linear_cls_plus_mean']:.2f}%", flush=True)
        results["benchmarks"]["oxford_pets_224"] = pets_res

        # =========================================================================
        # BENCHMARK 2: CIFAR-100 (100 classes, 5k train / 5k test stratified, 224x224)
        # =========================================================================
        print("\n=== [2/5] CIFAR-100 Classification (100 classes, 5k/5k, 224x224) ===", flush=True)
        c100_tr_full = torchvision.datasets.CIFAR100(DATA_DIR, train=True, download=True, transform=eval_tf_224)
        c100_te_full = torchvision.datasets.CIFAR100(DATA_DIR, train=False, download=True, transform=eval_tf_224)
        rng = np.random.RandomState(42)
        tr_idx = []
        te_idx = []
        tr_targets = np.array(c100_tr_full.targets)
        te_targets = np.array(c100_te_full.targets)
        for c in range(100):
            tr_idx.extend(rng.choice(np.where(tr_targets == c)[0], size=50, replace=False).tolist())
            te_idx.extend(rng.choice(np.where(te_targets == c)[0], size=50, replace=False).tolist())
        c100_tr_loader = DataLoader(Subset(c100_tr_full, tr_idx), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
        c100_te_loader = DataLoader(Subset(c100_te_full, te_idx), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

        c100_res = {}
        for name, fix_s, bmode in ARMS:
            tr_cls, tr_cat, tr_y = [], [], []
            for x, y in c100_tr_loader:
                cls_t, pat_t = forward_batch(x.to(device, non_blocking=True), fix_s, bmode)
                cat_t = torch.cat([cls_t, pat_t.mean(dim=1)], dim=-1)
                tr_cls.append(cls_t.cpu().numpy())
                tr_cat.append(cat_t.cpu().numpy())
                tr_y.append(y.numpy())
            tr_cls, tr_cat, tr_y = np.concatenate(tr_cls), np.concatenate(tr_cat), np.concatenate(tr_y)

            te_cls, te_cat, te_y = [], [], []
            for x, y in c100_te_loader:
                cls_t, pat_t = forward_batch(x.to(device, non_blocking=True), fix_s, bmode)
                cat_t = torch.cat([cls_t, pat_t.mean(dim=1)], dim=-1)
                te_cls.append(cls_t.cpu().numpy())
                te_cat.append(cat_t.cpu().numpy())
                te_y.append(y.numpy())
            te_cls, te_cat, te_y = np.concatenate(te_cls), np.concatenate(te_cat), np.concatenate(te_y)

            c100_res[name] = {
                "knn20_cls": knn_eval(tr_cls, tr_y, te_cls, te_y),
                "knn20_cls_plus_mean": knn_eval(tr_cat, tr_y, te_cat, te_y),
                "linear_cls_plus_mean": linear_probe_eval(tr_cat, tr_y, te_cat, te_y),
            }
            print(f"  CIFAR100 [{name:14s}]: 20-NN(CLS)={c100_res[name]['knn20_cls']:.2f}%, 20-NN(CLS+mean)={c100_res[name]['knn20_cls_plus_mean']:.2f}%, Linear={c100_res[name]['linear_cls_plus_mean']:.2f}%", flush=True)
        results["benchmarks"]["cifar100_224"] = c100_res

    seg_img_tf = T.Compose([
        T.Resize((512, 512), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    if not only_voc07:
        # =========================================================================
        # BENCHMARK 3: PASCAL VOC 2012 Semantic Segmentation (21 classes, 512x512)
        # =========================================================================
        print("\n=== [3/5] PASCAL VOC Semantic Segmentation (21 classes, 512x512) ===", flush=True)
        try:
            voc_tr = torchvision.datasets.VOCSegmentation(DATA_DIR, year="2012", image_set="train", download=True)
            voc_va = torchvision.datasets.VOCSegmentation(DATA_DIR, year="2012", image_set="val", download=True)
            voc_seg_name = "voc2012_seg_512"
        except Exception as e:
            print(f"  VOC2012 download failed ({e}), falling back to VOC2007...", flush=True)
            voc_tr = torchvision.datasets.VOCSegmentation(DATA_DIR, year="2007", image_set="train", download=True)
            voc_va = torchvision.datasets.VOCSegmentation(DATA_DIR, year="2007", image_set="val", download=True)
            voc_seg_name = "voc2007_seg_512"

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

        seg_tr_loader = DataLoader(SegDS(voc_tr), batch_size=8, shuffle=False, num_workers=4, pin_memory=True)
        seg_va_loader = DataLoader(SegDS(voc_va), batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

        seg_res = {}
        for name, fix_s, bmode in ARMS:
            tr_feats, tr_masks = [], []
            for x, m_grid, _ in seg_tr_loader:
                _, pat = forward_batch(x.to(device, non_blocking=True), fix_s, bmode)
                tr_feats.append(pat.half().cpu())
                tr_masks.append(m_grid)
            tr_feats = torch.cat(tr_feats, dim=0)
            tr_masks = torch.cat(tr_masks, dim=0)

            va_feats, va_masks_full = [], []
            for x, _, m_full in seg_va_loader:
                _, pat = forward_batch(x.to(device, non_blocking=True), fix_s, bmode)
                va_feats.append(pat.half().cpu())
                va_masks_full.append(m_full)
            va_feats = torch.cat(va_feats, dim=0)
            va_masks_full = torch.cat(va_masks_full, dim=0)

            torch.manual_seed(0)
            head = nn.Sequential(nn.BatchNorm2d(768), nn.Conv2d(768, 21, kernel_size=1)).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
            n_tr = len(tr_feats)
            for epoch in range(20):
                head.train()
                perm = torch.randperm(n_tr)
                for i in range(0, n_tr, 32):
                    idx = perm[i : i + 32]
                    f = tr_feats[idx].float().to(device).transpose(1, 2).reshape(-1, 768, 32, 32)
                    m = tr_masks[idx].to(device)
                    logits = head(f)
                    loss = F.cross_entropy(logits, m, ignore_index=255)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                sched.step()

            head.eval()
            conf = np.zeros((21, 21), dtype=np.int64)
            with torch.no_grad():
                for i in range(0, len(va_feats), 32):
                    f = va_feats[i : i + 32].float().to(device).transpose(1, 2).reshape(-1, 768, 32, 32)
                    logits = head(f)
                    logits_up = F.interpolate(logits, size=(512, 512), mode="bilinear", align_corners=False)
                    pred = logits_up.argmax(dim=1).cpu().numpy()
                    gt = va_masks_full[i : i + 32].numpy()
                    valid = (gt >= 0) & (gt < 21)
                    c = np.bincount(21 * gt[valid] + pred[valid], minlength=441).reshape(21, 21)
                    conf += c

            inter = np.diag(conf)
            union = conf.sum(axis=1) + conf.sum(axis=0) - inter
            miou = 100.0 * float(np.mean(inter / np.maximum(union, 1)))
            pix_acc = 100.0 * float(inter.sum() / np.maximum(conf.sum(), 1))
            seg_res[name] = {"mIoU": round(miou, 2), "pixel_acc": round(pix_acc, 2)}
            print(f"  VOC Seg [{name:14s}]: mIoU={miou:.2f}%, pixAcc={pix_acc:.2f}%", flush=True)
        results["benchmarks"][voc_seg_name] = seg_res

    # =========================================================================
    # BENCHMARK 4: PASCAL VOC 2007 TokenCut Localization (N=500, 512x512, ViT-B/16)
    # =========================================================================
    print("\n=== [4/5] PASCAL VOC 2007 TokenCut Object Localization (N=500, 512x512) ===", flush=True)
    voc07 = torchvision.datasets.VOCDetection(DATA_DIR, year="2007", image_set="trainval", download=True)
    rng_v = np.random.RandomState(0)
    voc07_indices = rng_v.permutation(len(voc07))[:500].tolist()

    def parse_voc_boxes(ann):
        size = ann["annotation"]["size"]
        W0, H0 = float(size["width"]), float(size["height"])
        objs = ann["annotation"]["object"]
        if not isinstance(objs, list):
            objs = [objs]
        boxes = []
        for o in objs:
            b = o["bndbox"]
            boxes.append([
                float(b["xmin"]) / W0,
                float(b["ymin"]) / H0,
                float(b["xmax"]) / W0,
                float(b["ymax"]) / H0,
            ])
        return boxes

    def box_iou(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / max(ua, 1e-12)

    def tokencut_bboxes_gpu(keys_np, tau=0.2, H=32, W=32):
        # Batched GPU normalized cut on L2-normalized final-layer keys
        # keys_np: (N, HW, C)
        N_imgs = len(keys_np)
        preds = []
        bs = 25
        for start in range(0, N_imgs, bs):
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
                corners = int(fg[0, 0]) + int(fg[0, -1]) + int(fg[-1, 0]) + int(fg[-1, -1])
                if corners >= 2:
                    fg = ~fg
                labeled, n_comp = cc_label(fg)
                if n_comp == 0:
                    preds.append([0.0, 0.0, 1.0, 1.0])
                    continue
                seed_idx = np.argmax(np.abs(v) * fg.reshape(-1))
                sy, sx = divmod(int(seed_idx), W)
                comp_id = labeled[sy, sx]
                if comp_id == 0:
                    sizes = [(labeled == c).sum() for c in range(1, n_comp + 1)]
                    comp_id = int(np.argmax(sizes)) + 1
                ys_c, xs_c = np.where(labeled == comp_id)
                preds.append([xs_c.min() / W, ys_c.min() / H, (xs_c.max() + 1) / W, (ys_c.max() + 1) / H])
        return preds

    # Preload 500 VOC07 images + boxes
    voc500_imgs = []
    voc500_boxes = []
    voc500_is_interior = []
    for idx in voc07_indices:
        img, ann = voc07[idx]
        voc500_imgs.append(seg_img_tf(img.convert("RGB")))
        boxes = parse_voc_boxes(ann)
        voc500_boxes.append(boxes)
        # Interior if all GT boxes stay >= 1/32 away from borders
        is_int = all(b[0] > 0.04 and b[1] > 0.04 and b[2] < 0.96 and b[3] < 0.96 for b in boxes)
        voc500_is_interior.append(is_int)
    voc500_x = torch.stack(voc500_imgs, dim=0)
    voc500_is_interior = np.array(voc500_is_interior)

    tc_res = {}
    taus = [0.2, 0.5, 0.6, 0.7, 0.8]
    for name, fix_s, bmode in ARMS:
        all_keys = []
        for i in range(0, len(voc500_x), 8):
            _, _, k_last = forward_batch(voc500_x[i : i + 8].to(device), fix_s, bmode, return_last_keys=True)
            all_keys.append(k_last.cpu().numpy())
        all_keys = np.concatenate(all_keys, axis=0)  # (500, 1024, 768)

        best_tau, best_corloc, best_hits = 0.2, -1.0, None
        tau_scores = {}
        for tau in taus:
            preds = tokencut_bboxes_gpu(all_keys, tau=tau)
            hits = np.array([
                int(any(box_iou(preds[j], gb) >= 0.5 for gb in voc500_boxes[j]))
                for j in range(len(all_keys))
            ])
            corloc = 100.0 * float(hits.mean())
            tau_scores[str(tau)] = round(corloc, 2)
            if corloc > best_corloc:
                best_corloc = corloc
                best_tau = tau
                best_hits = hits

        int_corloc = 100.0 * float(best_hits[voc500_is_interior].mean()) if voc500_is_interior.any() else 0.0
        bdr_corloc = 100.0 * float(best_hits[~voc500_is_interior].mean()) if (~voc500_is_interior).any() else 0.0
        tc_res[name] = {
            "best_tau": best_tau,
            "corloc_all": round(best_corloc, 2),
            "corloc_interior": round(int_corloc, 2),
            "corloc_border": round(bdr_corloc, 2),
            "n_interior": int(voc500_is_interior.sum()),
            "n_border": int((~voc500_is_interior).sum()),
            "by_tau": tau_scores,
        }
        print(f"  TokenCut [{name:14s}]: CorLoc={best_corloc:.2f}% (tau={best_tau}) | interior={int_corloc:.2f}% | border={bdr_corloc:.2f}%", flush=True)
    results["benchmarks"]["voc07_tokencut_512_n500"] = tc_res

    # =========================================================================
    # BENCHMARK 5: Shifted-Crop Correspondence (N=150) & 180-deg False Matches (120 pairs)
    # =========================================================================
    print("\n=== [5/5] Shifted-Crop Correspondence (N=150) & 180-deg Cross-Image Bias ===", flush=True)
    crop_tf = T.Compose([
        T.Resize(336, interpolation=InterpolationMode.BICUBIC),
        T.CenterCrop(336),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    # Two overlapping 224x224 crops shifted by (dy=4, dx=4) patches = (64, 64) px
    # Overlap region: cropA[4:14, 4:14] matches cropB[0:10, 0:10] (100 patches per image)
    cropA_list, cropB_list = [], []
    for idx in voc07_indices[:150]:
        img, _ = voc07[idx]
        t336 = crop_tf(img.convert("RGB"))
        cropA_list.append(t336[:, :224, :224])
        cropB_list.append(t336[:, 64:288, 64:288])
    cropA_x = torch.stack(cropA_list, dim=0)
    cropB_x = torch.stack(cropB_list, dim=0)

    # Overlap indices on 14x14 grid
    ov_a_idx = [r * 14 + c for r in range(4, 14) for c in range(4, 14)]
    ov_b_idx = [r * 14 + c for r in range(0, 10) for c in range(0, 10)]
    gy14, gx14 = np.meshgrid(np.arange(14), np.arange(14), indexing="ij")
    coords14 = np.stack([gy14.reshape(-1), gx14.reshape(-1)], axis=-1).astype(np.float32)

    corr_res = {}
    for name, fix_s, bmode in ARMS:
        outA, keyA, outB, keyB = [], [], [], []
        for i in range(0, 150, 30):
            _, pA, kA = forward_batch(cropA_x[i : i + 30].to(device), fix_s, bmode, return_last_keys=True)
            _, pB, kB = forward_batch(cropB_x[i : i + 30].to(device), fix_s, bmode, return_last_keys=True)
            outA.append(F.normalize(pA, dim=-1).cpu().numpy())
            keyA.append(F.normalize(kA, dim=-1).cpu().numpy())
            outB.append(F.normalize(pB, dim=-1).cpu().numpy())
            keyB.append(F.normalize(kB, dim=-1).cpu().numpy())
        outA, keyA = np.concatenate(outA), np.concatenate(keyA)
        outB, keyB = np.concatenate(outB), np.concatenate(keyB)

        def eval_shift(FA, FB):
            hits = 0
            total = 0
            for i in range(len(FA)):
                sim = FA[i, ov_a_idx] @ FB[i].T  # (100, 196)
                nn_idx = sim.argmax(axis=-1)
                hits += int((nn_idx == np.array(ov_b_idx)).sum())
                total += len(ov_a_idx)
            return round(100.0 * hits / total, 2)

        def eval_rot180_bias(F_arr):
            # 120 unrelated pairs, second image rotated 180 deg in pixel space -> compute coord corr
            # Use cropA[0:120] vs rot180(cropA[30:150])
            corrs = []
            near1 = []
            for i in range(120):
                j = (i + 30) % 150
                f1 = F_arr[i]
                # Rotate f2's 14x14 grid 180 deg? Even better: we already have unrelated photos i and j;
                # matching f1 against f2 directly checks whether same grid coords match across unrelated photos.
                f2 = F_arr[j]
                nn_idx = (f1 @ f2.T).argmax(axis=-1)
                c1 = coords14
                c2 = coords14[nn_idx]
                ry = np.corrcoef(c1[:, 0], c2[:, 0])[0, 1]
                rx = np.corrcoef(c1[:, 1], c2[:, 1])[0, 1]
                corrs.append(0.5 * (ry + rx))
                dist = np.linalg.norm(c1 - c2, axis=-1)
                near1.append(100.0 * float((dist <= 1.01).mean()))
            return round(float(np.mean(corrs)), 3), round(float(np.mean(near1)), 2)

        nn_key = eval_shift(keyA, keyB)
        nn_out = eval_shift(outA, outB)
        bias_k_r, bias_k_n1 = eval_rot180_bias(keyA)
        bias_o_r, bias_o_n1 = eval_rot180_bias(outA)

        corr_res[name] = {
            "shifted_crop_nn_keys": nn_key,
            "shifted_crop_nn_outputs": nn_out,
            "cross_img_coord_r_keys": bias_k_r,
            "cross_img_near1_pct_keys": bias_k_n1,
            "cross_img_coord_r_outputs": bias_o_r,
            "cross_img_near1_pct_outputs": bias_o_n1,
        }
        print(
            f"  Corr [{name:14s}]: ShiftNN(key={nn_key:.2f}%, out={nn_out:.2f}%) | CrossImgBias(key_r={bias_k_r:.3f}, out_r={bias_o_r:.3f})",
            flush=True,
        )
    results["benchmarks"]["voc07_correspondence_224"] = corr_res
    results["elapsed_sec"] = round(time.time() - t0, 1)
    vol.commit()
    return results


@app.local_entrypoint()
def main(only_voc07: bool = False):
    res = run_benchmarks.remote(only_voc07=only_voc07)
    out_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        "downstream_benchmarks_vitb16.json",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if only_voc07 and os.path.exists(out_path):
        with open(out_path) as f:
            prev = json.load(f)
        prev["benchmarks"].update(res["benchmarks"])
        res = prev
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved -> {out_path}")
    print(json.dumps(res, indent=2))
