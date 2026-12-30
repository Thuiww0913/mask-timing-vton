# When to Expand the Mask: Timing, Preservation, and Garment Fidelity in Diffusion Virtual Try-On

**Shiwei Tang**, **Jinguang Chen**\*, **Lili Ma**  
The Shaanxi Key Laboratory of Clothing Intelligence, School of Computer Science, Xi'an Polytechnic University, Xi'an 710048, Shaanxi, China

Code, evaluation manifests, per-request measurements, and summary tables for **"When to Expand the Mask: Timing, Preservation, and Garment Fidelity in Diffusion Virtual Try-On"**.

This repository provides cached paired latent mask switching (Eqs. 1-2), model-aware selective scheduling rules (`Tag`, `Lengthening-only`, and the tag-free `Auto` visual trigger), regional and product evaluation metrics, and CPU scripts that recompute the reported numerical tables from per-request measurements across frozen **IDM-VTON** and **CatVTON** pipelines.

## Main Results (VITON-HD, 2,032 Unpaired Requests, Seed 42)

| System | Contrast / Policy | Early Calls $m$ | $\Delta$ Lower MAE ($\times 10^3$) | $\Delta$ Sleeve (pp) | Product CLIP | FID $\downarrow$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| IDM-VTON | Early - Late | 2,032 | -16.05 [-17.05, -15.03] | +1.52 [+1.06, +2.01] | -0.00173 | 9.154 vs 11.430 |
| IDM-VTON | Always Early vs Original | 2,032 | +2.53 [+1.80, +3.34] | +1.42 [+0.97, +1.90] | 0.65982 | 9.154 |
| IDM-VTON | **Tag** vs Original | 665 | **+0.76** (-70%) | **+1.41** | 0.65918 | 9.116 |
| IDM-VTON | **Auto (tag-free)** vs Original | 914 | **+1.06** (-58%) | **+1.41** | 0.65936 | 9.142 |
| CatVTON | Early - Late | 2,032 | -12.69 [-13.59, -11.78] | -12.12 [-13.54, -10.70] | -0.01574 | 12.245 vs 11.960 |
| CatVTON | Always Early vs Original | 2,032 | +3.05 [+2.32, +3.83] | -12.10 [-13.51, -10.68] | 0.62551 | 12.245 |
| CatVTON | **Lengthening-only** vs Original | 334 | **+0.43** (-86%) | **+0.59** | 0.64079 | 10.477 |
| CatVTON | **Auto-Lengthening** vs Original | 523 | +0.85 (-72%) | +0.19 | 0.63921 | 10.641 |

Key diagnostics reproduced by the CPU evaluation scripts:
- Lower-garment preservation (Early vs. Late): improved on 1,915 / 1,992 (96.1%) eligible IDM-VTON requests and 1,872 / 1,992 (94.0%) CatVTON requests, with +1.20% and +0.65% paired generation latency overhead on an RTX 4090 D (zero extra U-Net calls).
- Spatial localization (`n = 296`): Early outputs are nearer Original than Full in the added lower region on 296 / 296 cases for both pipelines, while inside the original mask waist band 215 / 296 (72.6%) CatVTON outputs remain nearer Full compared with 96 / 296 (32.4%) for IDM-VTON (+40.2 pp, 95% CI [33.4, 47.0]).
- Early-step sensitivity in CatVTON (`n = 300`): expanding only steps 1-8 (`k = 8`) produces 84.2% of Early's final CLIP drop, while shifting the 17-step window to steps 9-25 reduces the drop by 75.9%.
- Dress Code validation (300 upper-body pairs, 289 with lower garments): CatVTON reproduces the trade-off with 78.2% lower-garment improvement (226 / 289), -0.03871 CLIP change, and 50.9% (147 / 289) joint preservation-CLIP conflict.

## Quickstart (CPU Numerical Recomputation)

Requires Python 3.11+ with `numpy` and `Pillow` (no GPU, dataset images, or checkpoints needed):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

python3 -m unittest discover -s tests
python3 scripts/recompute.py --extended --out outputs/replay
python3 scripts/inspect_tables.py
```

| Paper Result | Recomputed from `measurements/` on CPU |
| :--- | :--- |
| Table 1 | All 8 paired contrasts and 95% stratified bootstrap CIs (lower MAE and sleeve coverage) |
| Table 2 | Joint preservation-sleeve outcome counts on 1,721 common requests |
| Table 3 | Product CLIP means for all 17 rows (FID and KID computed via [scripts/table3.py](scripts/table3.py) from aligned Inception features) |
| Table 4 | All 15 selective policy rows (`Uniform`, `Draw`, `Tag`, `Lengthening-only`, and `Auto`) |
| `--extended` | Both 300-request timing sweeps, CatVTON 3-seed stability, paired and cross-model CLIP CIs, waistband localization (20,000-draw CI), `Auto` confusion (1,723) and untagged (309) subsets, Dress Code 300, and 120-trial runtime benchmarks |

## Usage Example

```python
from src import CATVTON_SCHEDULES, IDMVTON_SCHEDULES, decide_schedule_from_tags, decide_schedule_from_predictions

# Catalog-tag model-aware routing (Section 6.1)
for model, table in [("IDM-VTON", IDMVTON_SCHEDULES), ("CatVTON", CATVTON_SCHEDULES)]:
    choice = decide_schedule_from_tags(model, "Long Sleeve", "Short Sleeve")
    print(model, choice, table[choice].sequence)

# Tag-free Auto routing from frozen visual predictions
cat_auto = decide_schedule_from_predictions("CatVTON", source_long=False, target_long=True)  # "Early"
```

## Repository Layout

```text
mask-timing-vton/
├── README.md
├── LICENSE                       # MIT License
├── requirements.txt              # CPU dependencies for unit tests and numerical recomputation
├── DATA_SETUP.md                 # Dataset splits, SHA-256 digests, and checkpoint setup
├── IMAGE_RUNS.md                 # Generation, scoring, visual trigger, and FID/KID CLI guide
├── REPRODUCIBILITY.md            # Statistical protocol, bootstrap seeds, and data dictionary
├── src/
│   ├── schedules.py              # Step-indexed mask schedules (Eq. 1)
│   ├── mask_builder.py           # VITON-HD (LIP + OpenPose) and Dress Code (SCHP-ATR) builders
│   ├── paired_switching.py       # Cached paired latent switching for IDM-VTON and CatVTON (Eq. 2)
│   ├── visual_trigger.py         # Zero-training Auto visual trigger and selective routing rules
│   ├── metrics.py                # Lower MAE, sleeve coverage, CLIP ROI, SCHP-ATR, waistband bias
│   ├── stats_bootstrap.py        # Stratified paired bootstrap (Eq. 5) and Uniform/Draw baselines
│   ├── backbones.py              # IDM-VTON and CatVTON pipeline loaders
│   ├── benchmark.py              # Native 768x1024 request loader and per-image scorer
│   └── inference.py              # Single-request inference and visual-trigger wrappers
├── manifests/
│   ├── vitonhd_cohort.csv        # 2,032 unpaired VITON-HD requests, groups, and hash ranks
│   ├── vitonhd_stratified_300.csv# Exact 300 stratified VITON-HD requests (100 per group)
│   ├── dresscode_300_upper.csv   # Exact 300 Dress Code upper-body requests
│   ├── pair_digests.json         # SHA-256 split verification digests
│   ├── checkpoints.json          # Upstream checkpoint fingerprints
│   └── upstream.json             # Upstream source file fingerprints
├── measurements/                 # Per-request measurement CSVs backing CPU recomputation
├── results/                      # Reference summary CSVs matching the paper tables
├── scripts/
│   ├── recompute.py              # Recomputes Tables 1, 2, 4, Table 3 CLIP, and diagnostics
│   ├── diagnostics.py            # Supporting experiment checks invoked by --extended
│   ├── inspect_tables.py         # Prints formatted paper tables and summary checks
│   ├── benchmark.py              # CLI for generation, per-image scoring, and Auto triggering
│   ├── table3.py                 # CleanFID Inception extraction and Table 3 assembly
│   ├── distribution.py           # CleanFID FID and KID computation on 2032x2048 arrays
│   ├── verify_pairs.py           # Verifies local VITON-HD and Dress Code splits
│   └── verify_assets.py          # Verifies local upstream code and checkpoint fingerprints
└── tests/
    ├── test_core.py              # Core algorithm unit tests
    ├── test_release.py           # Manifest, import, and CLI checks
    └── test_replay.py            # Policy, spatial, and Dress Code numerical checks
```

## Full Image Experiments

1. Follow [DATA_SETUP.md](DATA_SETUP.md) to obtain VITON-HD, Dress Code, and pretrained checkpoints under their respective terms.
2. Follow [IMAGE_RUNS.md](IMAGE_RUNS.md) to configure the separate IDM-VTON and CatVTON environments and run generation, scoring, visual triggering, and CleanFID feature extraction.
3. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for denominators, bootstrap streams, and measurement column definitions.

## Data and Licensing

In compliance with VITON-HD and Dress Code research terms, this repository does not redistribute dataset images, generated outputs, pretrained weights, or Inception feature matrices. Code in this repository is released under the [MIT License](LICENSE); third-party datasets and models remain subject to their original licenses.

## Citation

```bibtex
@misc{tang2026masktiming,
  title  = {When to Expand the Mask: Timing, Preservation, and Garment Fidelity in Diffusion Virtual Try-On},
  author = {Tang, Shiwei and Chen, Jinguang and Ma, Lili},
  year   = {2026},
  note   = {Code and evaluation release},
  url    = {https://github.com/Thuiww0913/mask-timing-vton}
}
```
