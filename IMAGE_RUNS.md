# Image experiments

Use licensed dataset copies and a working directory outside this repository. The commands below assume a POSIX shell at the repository root. Replace the paths with your own. Start with the default single request; setting `--limit 0` processes the entire selected split.

## Model environments

Use separate environments for the two upstream repositories. These are the versions observed during the study. Follow the corresponding repository for additional dependencies. The offline [requirements](requirements.txt) cover numerical analysis only.

| Component | IDM-VTON and scoring | CatVTON and Auto |
|---|---|---|
| Python, torch, torchvision | 3.12.8, 2.7.1+cu128, 0.22.1+cu128 | same |
| NumPy, Pillow, opencv-python-headless | 2.2.6, 12.3.0, 4.13.0.92 | same |
| diffusers, transformers | 0.25.0, 4.36.2 | 0.34.0, 4.55.0 |
| accelerate, huggingface-hub | 0.26.1, 0.25.2 | 1.10.0, 0.36.2 |
| Evaluation | onnxruntime 1.23.2, clean-fid 0.1.35, SciPy 1.16.1 | onnxruntime 1.23.2, open-clip-torch 3.1.0 |

The study used a single RTX 4090 D with batch size one for generation. Use the CPU for evaluation. Install setuptools for the upstream imports. Use the [IDM-VTON checkout](https://github.com/yisol/IDM-VTON/tree/06ad89ba2f78d77a5ba21d7f7fd392254971fda2) and the [mask-based CatVTON checkout](https://github.com/Zheng-Chong/CatVTON-Page/tree/7818397f25613beedb3d861a34769f607cfcf3b1). The release imports the original source files directly.

The [checkpoint manifest](manifests/checkpoints.json) lists the model repositories, revisions, filenames, sizes and checksums. Place each listed file under `$WEIGHTS/<key>/<path>`, preserving the relative path. Keys are idm, cat, sd15 and vae. The [source manifest](manifests/upstream.json) records the checkout fingerprints. Verify the inference files and weights before a long job.

```bash
export VITON=/data/vitonhd
export DRESS=/data/DressCode-Test
export WORK=/data/vton-outputs
export IDM=/models/IDM-VTON
export CAT=/models/CatVTON
export WEIGHTS=/models/checkpoints
export ATR=/models/parsing_atr.onnx
export PRODUCT=openai/clip-vit-large-patch14
export AUTO=/models/ViT-L-14.pt
export INCEPTION=/models/inception
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python scripts/verify_assets.py idm "$IDM" "$WEIGHTS"
python scripts/verify_assets.py cat "$CAT" "$WEIGHTS"
python scripts/verify_pairs.py vitonhd "$VITON/test_pairs.txt"
python scripts/verify_pairs.py dresscode "$DRESS/test_pairs_unpaired.txt"
```

See [DATA_SETUP.md](DATA_SETUP.md) for dataset and checkpoint details. Place the test metadata in `$VITON/test/vitonhd_test_tagged.json`. Under `test/` retain the original image, cloth, cloth-mask, agnostic-mask, image-parse-v3, openpose_json and image-densepose folders. Under `$DRESS` retain person, cloth, mask and the unpaired list.

## Generate and score

Run each model in its own environment. The first command in each block uses seed 42 and the first registered request. Include `--subset` for the balanced 300 VITON-HD requests. Set `--seed 43` or `--seed 44` for repeated runs. Use the same selection for scoring as for generation.

```bash
# IDM-VTON environment
python scripts/benchmark.py generate vitonhd "$VITON" "$WORK" --model idm --schedule Early --upstream "$IDM" --weights "$WEIGHTS"

# CatVTON environment
python scripts/benchmark.py generate vitonhd "$VITON" "$WORK" --model cat --schedule Early --upstream "$CAT" --weights "$WEIGHTS"
python scripts/benchmark.py generate dresscode "$DRESS" "$WORK" --model cat --schedule Early --upstream "$CAT" --weights "$WEIGHTS" --atr "$ATR"
python scripts/benchmark.py trigger vitonhd "$VITON" "$WORK" --atr "$ATR" --clip "$AUTO"

# Scoring environment
python scripts/benchmark.py score vitonhd "$VITON" "$WORK" --model idm --schedule Early --atr "$ATR" --product "$PRODUCT"
python scripts/benchmark.py score vitonhd "$VITON" "$WORK" --model cat --schedule Early --atr "$ATR" --product "$PRODUCT"
python scripts/benchmark.py score dresscode "$DRESS" "$WORK" --model cat --schedule Early --atr "$ATR" --product "$PRODUCT"
```

Generation writes one-based, four-digit PNGs under `WORK/dataset/model/seed/schedule`. Spaces in schedule names become underscores and letters are lowercase. The subset retains global row numbers. Existing readable PNGs are reused. Use a fresh WORK directory after changing any code, data or model configuration. Run each output range with one writer. Score CSVs are saved alongside images and trigger CSVs under `WORK/vitonhd/trigger`. Existing CSVs are protected. The score files use the same units as the per-request [measurements](measurements/). Compare by row ID. For Dress Code, row means sample position. Fresh scores stay separate from the supplied numerical replay.

## Experiment matrix

Use the exact schedule strings below, quoting names containing spaces. The [schedule definitions](src/schedules.py) map them to one-based calls.

| Split | Model | Seeds | Schedules |
|---|---|---|---|
| VITON-HD 2,032 | IDM-VTON | 42 | Original, Early, Middle, Late, Inner early, Inner late |
| VITON-HD 2,032 | CatVTON | 42 | Original, Early, Late |
| VITON-HD 300 | IDM-VTON | 42, 43, 44 | Original, Initial k=5, Early, Initial k=15, Initial k=20, Full, Slide 6-15, Middle, Slide 16-25, Late |
| VITON-HD 300 | CatVTON | 42 | Original, Initial k=8, Early, Initial k=25, Initial k=34, Full, Slide 9-25, Middle, Slide 26-42, Late, Inner early, Inner late |
| VITON-HD 300 | CatVTON | 43, 44 | Original, Early, Late |
| Dress Code upper 300 | CatVTON | 42 | Original, Early, Late |

For policies, select each request's Original or Early result according to [the rules](src/visual_trigger.py). This requires no extra diffusion. The stored replay reconstructs Auto from the recorded visual signals. The trigger command can regenerate the binary predictions separately. The benchmark loader reads metadata to verify the cohort. The visual classifier receives only images, the parsing map, arm geometry and the crop.

## FID and KID

Use the scoring environment. Provide the original CleanFID `inception-2015-12-05.pt` in the INCEPTION directory. The first command requires the nine complete seed-42 generation folders from the first two rows of the matrix. It creates a new folder with the real reference and nine generated arrays. The second command assembles all 17 policies from aligned features and the recorded decisions. To use existing arrays, skip extraction and use the names `real.npy`, `idm_original.npy`, `cat_early.npy` and the corresponding model and schedule names for the other settings.

```bash
python scripts/table3.py "$WORK/features" --extract "$VITON" "$WORK" "$INCEPTION"
python scripts/table3.py "$WORK/features" > "$WORK/table3_distribution.csv"
```

Add `--check` when verifying against the saved reference tables to check agreement to three decimals. Minor floating-point differences may arise across CUDA, PyTorch, and BLAS versions.
