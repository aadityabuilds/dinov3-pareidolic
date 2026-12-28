# dinov3-pareidolic

Why is DinoV3 pareidolic?

Code and results to reproduce the white-noise pareidolia experiments on DINOv3 (and cross-architecture 2D RoPE ViT controls).

## Structure

- `scripts/` — Reproduction scripts:
  - `exp_ultra_cpu_suite.py` — DINOv3 `2×2` Toroidal RoPE + Bidirectional Prefix Un-Rotation, depth amplification, and FFT spectrum.
  - `exp_tokencut_voc07.py` — VOC07 TokenCut comparison against PSC.
  - `exp_other_vits_cpu.py` — Cross-architecture `2×2` evaluation on non-DINOv3 ViTs.
  - `build_figures.py` — Regenerates `figures/fig2`–`fig5` from `results/`.
- `results/` — Raw JSON outputs from the experiments.
- `figures/` — Figures generated from `results/`.

## Quickstart

```bash
pip install -r requirements.txt
python scripts/build_figures.py
```
