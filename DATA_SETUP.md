# Data and Model Setup

The offline CPU scripts (`scripts/recompute.py --extended`) run directly from `measurements/` and `manifests/`. End-to-end image generation and scoring require obtaining the datasets and frozen checkpoints below under their respective terms. Keep datasets, generated outputs, and model weights outside this repository.

## 1. VITON-HD (2,032 Unpaired Test Requests)

Obtain [VITON-HD](https://github.com/shadow2496/VITON-HD) under its academic research terms. The experiments used the [CatVTON packaged split](https://huggingface.co/datasets/zhengchong/VITON-HD/commit/9503edcd18fc08870c53e423d95cd6d5027b6ca2) together with [IDM-VTON test metadata](https://github.com/yisol/IDM-VTON/blob/06ad89ba2f78d77a5ba21d7f7fd392254971fda2/vitonhd_test_tagged.json):

| Input | SHA-256 |
| :--- | :--- |
| VITON-HD test archive | `797af8b439fea09147aa7847bea6047e38df8b8e49e4510b423f7de0e9d29c52` |
| `vitonhd_test_tagged.json` | `ff196c077cf27ace24a1710fba53a2719606f60983f583aebcb61d0b3730a1dc` |

Verify your local `test_pairs.txt` against the exact split digests:

```bash
python3 scripts/verify_pairs.py vitonhd /path/to/vitonhd/test_pairs.txt
```

- `manifests/vitonhd_cohort.csv` lists all 2,032 requests in lexicographic order of the source filename (`row = 1..2032`), along with transition group (`shorten`: 331, `lengthen`: 334, `remaining`: 1,367), deterministic `hash_rank`, and incomplete-tag indicator (`309` incomplete pairs).
- `manifests/vitonhd_stratified_300.csv` lists the exact 300-request stratified subset (100 per stratum) in run order.
- Mask preprocessing at `768 x 1024` uses `select_primary_person`, `build_vitonhd_mask_pair`, and `mask_to_pil` on person RGB, catalog RGB and mask, clothing-agnostic mask, LIP parse (`image-parse-v3`), OpenPose JSON (`openpose_json`), and DensePose (`image-densepose`, for IDM-VTON). Install `opencv-python-headless` to match the exact rasterization; Pillow fallbacks are intended only for lightweight unit tests.

## 2. Dress Code (300 Upper-Body Requests)

Follow the [Dress Code access procedure](https://github.com/aimagelab/dress-code). Cross-dataset validation used the [preprocessed test archive](https://huggingface.co/datasets/zhengchong/DressCode-Test/tree/main) (SHA-256 `9c247ba1fb9c401a3842627f4746225a61712cdf50f8b91be2ae63171ecaa2b3`), selecting the 1,800 rows labeled `upper`, sorting by SHA-256 of the UTF-8 source filename, and taking the first 300 pairs.

- The exact 300 upper-body pairs are listed in `manifests/dresscode_300_upper.csv`.
- Verify your local split with:
  ```bash
  python3 scripts/verify_pairs.py dresscode /path/to/DressCode-Test/test_pairs_unpaired.txt
  ```
- Mask expansion uses `build_dresscode_mask_pair` on the supplied mask (`> 127`) and frozen SCHP-ATR upper-clothing/arm labels `(4, 7, 14, 15)`. The fixed output crop applies `compute_source_garment_roi` to the nearest-neighbor `384 x 512` ATR upper-clothing indicator `(4, 7)` and compares against the full catalog image.

## 3. Frozen Try-On Backbones and Evaluation Models

- **IDM-VTON:** [IDM-VTON](https://github.com/yisol/IDM-VTON/tree/06ad89ba2f78d77a5ba21d7f7fd392254971fda2) with DDPM, `float16`, 30 steps, guidance scale `2.0`. Garment captions concatenate available `sleeveLength`, `neckLine`, and `item` categories with trailing spaces, falling back to `shirts` when a target entry is absent (158 pairs).
- **CatVTON:** Mask-based [CatVTON](https://github.com/Zheng-Chong/CatVTON-Page/tree/7818397f25613beedb3d861a34769f607cfcf3b1) (`mix-48k-1024`), `bfloat16`, 50 steps, guidance scale `2.5`, `eta = 1.0`. Switching modifies only the top person half `x[:, 4:9, :128]` while keeping the bottom product half and its zero mask fixed.
- **SCHP-ATR (`parsing_atr.onnx`):** Frozen 18-class [SCHP-ATR ONNX model](https://huggingface.co/yisol/IDM-VTON/blob/main/humanparsing/parsing_atr.onnx), SHA-256 `04c7d1d070d0e0ae943d86b18cb5aaaea9e278d97462e9cfb270cbbe4cd977f4` (ONNX Runtime CPU + OpenCV).
- **Visual trigger (`Auto`):** Frozen [OpenAI CLIP](https://github.com/openai/CLIP) `ViT-L/14` (`ViT-L-14.pt`), SHA-256 `b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836`, using projected 768-D image/text features with the four fixed prompts in `src/visual_trigger.py`.
- **Product similarity CLIP encoder:** Frozen 1,024-D pooled `CLIPVisionModel` (`openai/clip-vit-large-patch14`, without text projection) loaded via `src.metrics.load_product_scorer`. Both standard HuggingFace checkpoints (`"openai/clip-vit-large-patch14"` or local directory) and equivalent LDM `.ckpt` files storing the vision branch under `cond_stage_model.transformer.*` are supported.
- **Distributional metrics (FID / KID):** [CleanFID](https://github.com/GaParmar/clean-fid) `clean` mode at native resolution with `inception-2015-12-05.pt`, CPU batches of 8, producing aligned `2032 x 2048` feature arrays for `scripts/table3.py` and `scripts/distribution.py`.

See [IMAGE_RUNS.md](IMAGE_RUNS.md) for the IDM-VTON / CatVTON environments and CLI commands.
