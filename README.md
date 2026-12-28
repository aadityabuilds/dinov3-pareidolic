# dinov3-pareidolic

Code, data, and figures accompanying our study on why DINOv3 hallucinates smooth 2D waves on pure white noise.

## Overview

Despite using relative 2D RoPE, frozen DINOv3 checkpoints (`ViT-S/16` through `ViT-7B/16`) produce repeatable low-frequency 2D waves on i.i.d. Gaussian white noise. Closing two architectural symmetry leaks at inference time—**Toroidal 2D RoPE** and **Bidirectional Prefix Un-Rotation** (zero weights modified)—eliminates the white-noise template across all 7 official DINOv3 ViT checkpoints and tested resolutions/aspect ratios.

## Repository Layout

- `blog/post.md` — Draft write-up with figures and appendix.
- `figures/` — Publication figures (`fig1`–`fig5`).
- `results/` — Raw JSON outputs from all experiments (7-model `2×2` ablation, multi-resolution/aspect-ratio suite, CPU verification suite, 2D FFT spectrum, VOC07 TokenCut vs. PSC, and head-level circuit attribution).
- `scripts/` — Experiment and figure-generation scripts.

## Regenerating Figures

```bash
pip install -r requirements.txt
python scripts/build_figures.py
```
