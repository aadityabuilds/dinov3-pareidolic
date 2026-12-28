# Why DINOv3 Sees Waves in Pure Static

Feed pure TV static into DINOv3. Because DINOv3 uses **relative 2D RoPE**, patches should only know how far apart they are—not where they sit on the screen. Feed in random static, and you should get random static back.

Instead, every DINOv3 model (`ViT-S` to `7B`) outputs almost the **exact same smooth 2D wave** every time (`0.87–0.89` repeatability at `256²`, climbing to `0.977` at `1024²`).

![Erasing DINOv3's white-noise ghost in two steps](../figures/fig1_ghost_removal_magma.png)
*Figure 1: DINOv3 ViT-L/16 (`512×512`) on one pure white-noise image along its top 3 PCs. Fixing only one leak leaves the waves intact (`0.916`, `0.879`). Fixing both turns the output back into pure static (`0.000`) without changing a single weight.*

---

## Why Waves?

[Lin et al. (2026)](https://arxiv.org/abs/2611.31238) recently showed that patch-level training (`iBOT`) keeps these white-noise waves alive to the final layer—but left open *how* a relative-RoPE model generates a fixed wave pattern from pure static in the first place.

Two architectural leaks explain it:

1. **Image edges:** Corner patches have different neighborhoods than center patches, and DINOv3's RoPE angles don't wrap around the grid.
2. **Un-rotated `[CLS]` and register tokens:** Image patches rotate by their $(x, y)$ angle, while `[CLS]` and the 4 registers sit at `0°`. Their dot product $R(\theta(x,y))q \cdot k_{\text{prefix}}$ is literally a smooth 2D sine/cosine wave in $(x, y)$.

Because DINOv3's RoPE frequencies sit at `0.03–2.0` cycles per image, any leaked position signal naturally looks like a slow 1- to 2-cycle wave. A 2D FFT confirms `84.3%` of the ghost's energy sits at $k \le 2$ cycles/image.

![Why waves? Two RoPE leaks and the low-frequency ghost spectrum](../figures/fig2_why_waves.png)
*Figure 2: The two leaks, their zero-weight inference switches (`Toroidal 2D RoPE` + `Bidirectional Prefix Un-Rotation`), and the measured 2D FFT power spectrum of DINOv3-S/16's white-noise ghost (`70.2%` at `k = 1`, `84.3%` at `k ≤ 2`).*

---

## Closing Both Leaks Erases the Ghost

At inference time—zero weights changed—we apply two switches:

1. **Toroidal 2D RoPE:** Snap RoPE frequencies to exact integer cycles around the image grid.
2. **Bidirectional Prefix Un-Rotation:** Remove RoPE from both patch↔prefix attention directions.

Fixing only one leak leaves the ghost alive. Fixing both drives white-noise repeatability to **`0.000`** across all **7 DINOv3 checkpoints** (`ViT-S` to `7B`, Web and Satellite) and every tested resolution and aspect ratio (`256²` up to `1024²`, plus `1:2` and `2:1` grids), while making real-photo features **99.999%+ shift-equivariant**.

![Closing both leaks erases the ghost across all 7 DINOv3 models and grid shapes](../figures/fig3_models_and_resolutions.png)
*Figure 3: `2×2` ablation across all 7 DINOv3 checkpoints (`256²`, left) and across resolutions and aspect ratios on `ViT-L/16` (right). Both switches together collapse the ghost to `0.000` everywhere.*

---

## Inside the Network: Early Seeds, 86× Late Amplification

Tracing raw template energy across all 12 blocks of `DINOv3-S/16` shows how the wave builds up:

- Even when late blocks `L4–L11` are **100% shift-equivariant** (zero leaks of their own), they still amplify tiny early `L0–L3` seeds **`86×`** in raw energy (`22.7 → 1,958.6`).
- Under Toroidal RoPE, un-rotating `Patch Q → Prefix K` alone erases the *mean* ghost, while **both** directions are required for exact per-image shift equivariance (`0.0001–0.0002%` error).

![Inside the network: early seeds get amplified 86x, and both prefix directions matter](../figures/fig4_amplification_and_direction.png)
*Figure 4: (A) Raw template energy across blocks of `DINOv3-S/16`: equivariant late blocks amplify early seeds `86×`. (B) Per-image cyclic shift error across prefix directions.*

---

## vs. Lin et al.'s PSC

Lin et al.'s **PSC** removes pareidolia post-hoc from final-layer keys using SVD on a noise image. Head-to-head on `DINOv3-S/16`:

- **Pure positional debiasing (`rot180` cross-image pairs):** Our fix cuts residual coordinate bias **`2.6×` lower than PSC** (`r = +0.057` vs. `+0.148`).
- **VOC07 TokenCut object discovery:** Our fix recovers `+15.2 pp` over Raw (`40.0% → 55.2%`), but **PSC wins overall (`67.6%`)**. Splitting by box location shows why: we **tie PSC on interior objects (`61.9%`)** and lose only on border-touching objects (`51.9%` vs. `67.1%`) because toroidal wrapping creates edge seams.

![Head-to-head vs PSC: tied on interior objects, better on positional bias, worse on borders](../figures/fig5_psc_dissociation.png)
*Figure 5: (A) VOC07 TokenCut CorLoc (%): exact tie with PSC on interior objects (`61.9%`), `-15.2 pp` gap on border-touching objects from toroidal wrap seams. (B) `180°`-rotated cross-image positional bias: `2.6×` lower than PSC.*

---

## Appendix: Credit, Caveats & Details

- **Prior art:** [Mannes et al. (2610.13992, App. E.2)](https://arxiv.org/abs/2610.13992) previously identified image borders and un-rotated prefix tokens as position leaks in DINOv3 ViT-S/B; [ViT-5 (2602.08071)](https://arxiv.org/abs/2602.08071) identified un-rotated register bias under RoPE at training time; [SpheRoPE (2606.32033)](https://arxiv.org/abs/2606.32033) introduced integer-cycle RoPE snapping for panorama diffusion; [Islam et al. (2001.08248)](https://arxiv.org/abs/2001.08248) first showed border leakage in CNNs. Related debiasing work: [Lin et al. (2611.31238)](https://arxiv.org/abs/2611.31238), [DVT (2401.02957)](https://arxiv.org/abs/2401.02957), [BFD (2601.05328)](https://arxiv.org/abs/2601.05328), [INSID3 (2603.28480)](https://arxiv.org/abs/2603.28480), [FoRIS (2609.03384)](https://arxiv.org/abs/2609.03384), and [Pujol Vidal et al. (2612.31437)](https://arxiv.org/abs/2612.31437). Our contribution is closing both leaks jointly on frozen DINOv3 to prove sufficiency for Lin et al.'s white-noise waves, quantifying the `86×` amplification, and diagnosing the PSC border-wrap tradeoff.
- **Single-image sanity check:** Shift equivariance automatically makes cross-image averages flat. Checking single-image spatial autocorrelation (`32` noise images, `ViT-S/16`) confirms the wave is genuinely gone per image (final-key `PC1` Moran's $I$ $z$: `15.37 → 0.12`).
- **Toroidal RoPE cost & precision:** Snapping to integer cycles zeroes `11/16` low-frequency RoPE pairs per axis on `ViT-S/16` (contributing to the border TokenCut drop and shifted-crop NN accuracy drop: `Prefix-Only` gets `82.32%` vs. Raw `80.21%`, PSC `81.51%`, `Both` `69.81%`). FP32 shift error is `0.0003–0.0008%` (`ViT-S/B/L/H+`); BF16 `ViT-7B` retains `1.09–2.14%` rounding error.
- **FFT & TokenCut protocol notes:** The 2D FFT confirms low-frequency concentration consistent with DINOv3's RoPE band, not a channel-by-channel causal frequency proof. VOC07 TokenCut used a `N = 250` trainval subset with per-arm best-$\tau$ selection (`0.6–0.8`).
- **Why box jittering didn't stop it:** Box jittering scales the `[-1, 1]²` coordinate box during training, but never removes image edges or rotates prefix tokens.
- **Reproducibility:** `scripts/exp_tokencut_voc07.py`, `scripts/exp_ultra_cpu_suite.py`, `scripts/build_figures.py`.
