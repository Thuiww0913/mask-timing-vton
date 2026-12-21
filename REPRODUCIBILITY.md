# Statistical protocol

## Scope

The offline workflow requires Python 3.11+ with NumPy 2.x and Pillow 10+. Run `python3 scripts/recompute.py --extended`. Calculations use the per-request records in [measurements](measurements/) and the split definitions in [manifests](manifests/). Reference CSVs in [results](results/) are checked against the recomputed estimates, and missing scores are never imputed with zeros.

### Units and matching

* A VITON-HD row is a one-based index in the source-sorted unpaired list. A subset position is a one-based index in the 300-request run order. Sample IDs can be linked to the original data by holders of the benchmark split.
* Sample counts depend on the metric. Among 2,032 requests, 1,992 have lower-garment support, 1,756 have sleeve support, and 1,721 have both. On the balanced 300, the CatVTON inner comparison has 297 eligible lower regions and 284 sleeve scores. Spatial diagnostics use 296 requests with the two required regions. Dress Code has 289 eligible lower regions and 300 product scores.
* Missing measurements are blank. Retain matched valid pairs within each stratum. Lower MAE and raw sleeve coverage are fractions. Table 1 scales MAE by 1,000. Tables 1 and 4 use percentage points for changes in coverage. The CatVTON three-seed CSV retains sleeve fractions. Table 3 scales KID by 1,000.
* A negative lower MAE difference favors the first setting. A positive coverage or product difference favors the first setting. Equal sleeve scores form a separate category in Table 2.

### Sampling and uncertainty

Use the population weights (331, 334, 1,367) / 2,032 for shortening, lengthening and remaining requests, including the balanced 100-per-stratum sample. Compute paired differences at source level. For multiple seeds, average the differences for each source before resampling. Report the 2.5th and 97.5th percentiles of 5,000 draws.

| Analysis | Order and random stream |
|---|---|
| Table 1 | IDM-VTON uses sorted rows and seed 12032026. CatVTON uses hash order within each stratum and seed 18122026. |
| Product contrasts | Seed 12032026. Alternate strata within each of 25 batches of 200 draws. For the cross-model comparison take the CatVTON change minus the IDM-VTON change per source first. |
| Auto and CatVTON windows | Complete each stratum before moving to the next. Seed 18122026 for regional metrics, 12032026 for product similarity. |
| CatVTON three-seed estimates | All three seeds must be valid. Use run order within each stratum and seed 12032026. |
| Spatial difference | Pair both models on each of 296 sources. Resample four joint outcome categories within each group with 20,000 multinomial draws and seed 18122026. Pool by valid sample counts to describe the subset. |
| Dress Code | Resample valid requests in sample order, seed 12032026, with no VITON-HD weights. |
| FID and KID | Reassemble each selected feature matrix before scoring. Use CleanFID with 100 subsets of 1,000 and NumPy legacy seed 12032026 reset for each KID evaluation. |

For a uniform draw of m requests from N, the expected change in an average is m/N times the Always Early change. Each fixed Draw uses a fresh NumPy default_rng(18122026) and selects m sorted row positions without replacement. The expectation formula does not apply to FID or KID.

### Measurement files

| Files | Meaning |
|---|---|
| `idm_*.csv`, `cat_*.csv` except sweeps | Seed-42 lower MAE, sleeve fraction and, where available, pooled product CLIP cosine. CatVTON inner files contain only the 300-request sample, without CLIP. |
| `idm_sweep.csv`, `cat_sweep.csv` | One row per subset position, seed and (start, duration) window. Zero duration is Original. IDM-VTON has 9,000 rows. CatVTON has 4,800 rows including the additional two seeds on three schedules. |
| `visual.csv` | Source upper-clothing count and support size. Use twice the count ≥ support for long sleeves. If support is zero, compare the two source cosines (41 fallbacks). Always compare the two target cosines. |
| `binary_labels.csv` | Derived long versus other labels on 1,723 complete cases. A cropped sleeve counts as non-long for binary diagnostics and is excluded from strict transitions. |
| `regions.csv` | Absolute RGB difference sums for five pairs of outputs. Divide by 3 × 255 × pixel count before taking medians. Zero pixels indicate an unavailable region. |
| `dresscode.csv` | Original, Early and Late scores in sampled upper-body pair order. |
| `timing.csv` | 120 trials after four warmups per setting, paired within model and request. Latency includes VAE encoding, denoising and decoding with inputs ready. Trigger inference, scoring and disk I/O are excluded. Memory is peak allocated GiB. |

The `--out` option writes unrounded main table estimates to CSV files, and `--extended` runs all supporting experiment checks. Reference tables are stored in [results](results/).
