# dinov3-pareidolic

Feed DINOv3 pure random static and it still outputs smooth, repeatable 2D patterns across the image grid. We show that these patterns depend on two positional leaks in its 2D RoPE attention—finite image borders and un-rotated `[CLS]`/register tokens—and that closing both at inference time (without changing a single weight) eliminates the fixed, grid-aligned patterns across DINOv3 sizes and other 2D RoPE Vision Transformers.

## Downstream Benchmarks (`DINOv3 ViT-B/16`, Before vs. After)

See [`scripts/exp_official_dinov3_benchmarks_modal.py`](scripts/exp_official_dinov3_benchmarks_modal.py), [`results/official_dinov3_benchmarks_vitb16.json`](results/official_dinov3_benchmarks_vitb16.json), and [`results/downstream_benchmarks_ci_vitb16.json`](results/downstream_benchmarks_ci_vitb16.json).

| Benchmark | Before fix | After fix |
| --- | --- | --- |
| ADE20K segmentation mIoU (3 seeds) | 49.04 ± 0.09% | 44.61 ± 0.27% |
| PASCAL VOC 2012 segmentation mIoU (3 seeds) | 86.26 ± 0.42% | 83.79 ± 0.24% |
| NYUv2 monocular depth RMSE ↓ (3 seeds) | 0.443 ± 0.014 | 0.541 ± 0.011 |
| DAVIS-2017 video segmentation J&F | 69.45% | 66.22% |
| SPair-71k semantic correspondence PCK@0.1 | 53.59% | 51.10% |
| ROxford-5k retrieval Hard / Medium mAP | 62.01% / 77.74% | 56.41% / 72.00% |
| PASCAL VOC 2007 TokenCut CorLoc (3 runs) | 48.80 ± 6.83% | **69.73 ± 0.57%** |
| Oxford-IIIT Pets linear probe (3 seeds) | 96.47 ± 0.41% | 95.88 ± 0.31% |
| CIFAR-100 linear probe (3 seeds) | 87.01 ± 0.34% | 78.77 ± 0.53% |
| Shifted-crop key correspondence (3 runs) | 63.72 ± 3.61% | **70.87 ± 1.52%** |
| Unrelated-photo positional bias r ↓ (3 runs) | 0.782 ± 0.033 | **0.201 ± 0.015** |
