# FracAtlas Dataset Guide

> **Never commit dataset images, archives, or derived patient-like assets to GitHub.**
> All contents under `data/` except this `README.md` are excluded in `.gitignore`.

## 1. Source & Citation

- **Dataset URL:** https://figshare.com/articles/dataset/The_dataset/22363012
- **DOI (Dataset):** `10.6084/m9.figshare.22363012`
- **Paper:** https://www.nature.com/articles/s41597-023-02432-4
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)

Please cite both the *Scientific Data* paper and the Figshare dataset:

```bibtex
@article{Abedeen_2023,
  title = {{FracAtlas}: A Dataset for Fracture Classification, Localization and Segmentation of Musculoskeletal Radiographs},
  author = {Iftekharul Abedeen and Md. Ashiqur Rahman and Fatema Zohra Prottyasha and Tasnim Ahmed and Tareque Mohmud Chowdhury and Swakkhar Shatabda},
  year = {2023},
  month = {aug},
  journal = {Scientific Data},
  publisher = {Springer Science and Business Media {LLC}},
  volume = {10},
  number = {1},
  pages = {521},
  doi = {10.1038/s41597-023-02432-4}
}

@dataset{Abedeen_figshare_2023,
  title = {FracAtlas: A Dataset for Fracture Classification, Localization and Segmentation of Musculoskeletal Radiographs},
  author = {Iftekharul Abedeen and Md. Ashiqur Rahman and Fatema Zohra Prottyasha and Tasnim Ahmed and Tareque Mohmud Chowdhury and Swakkhar Shatabda},
  year = {2023},
  publisher = {figshare},
  doi = {10.6084/m9.figshare.22363012}
}
```

## 2. Documented Archive Structure

Per the FracAtlas publication and Figshare release, the extracted archive (`FracAtlas.zip`) is organized as:

```text
data/FracAtlas/
├── dataset.csv
├── images/
│   ├── Fractured/
│   └── Non-fractured/
├── Annotations/
│   ├── COCO JSON/
│   ├── PASCAL VOC/
│   ├── VGG JSON/
│   └── YOLO/
└── utilities/
    ├── Fracture Split/
    │   ├── train.csv
    │   ├── valid.csv
    │   └── test.csv
    └── <conversion notebooks/scripts>
```

> **Note:** Exact subfolder casing and filenames (for example `Non-fractured` vs `Non_fractured`, or `utilities` vs `Utility`) can vary slightly across mirrors. Always run `scripts/inspect_dataset.py` on your local copy before Phase 2 preparation.

### Reported Dataset Summary (from Abedeen et al., 2023)

- **Total images:** 4,083 musculoskeletal radiographs (`.jpg`)
- **Fractured:** 717 (~17.6%)
- **Non-fractured:** 3,366 (~82.4%)
- **Anatomical regions:** hand, leg, hip, shoulder
- **Metadata columns in `dataset.csv`:** typically include `image_id`, `hand`, `leg`, `hip`, `shoulder`, `hardware`, `multiscan`, `fractured` (and possibly additional columns depending on archive version — verify with `scripts/inspect_dataset.py`).

These figures are cited from the published paper and will be replaced/verified with exact local counts once the archive is placed locally and inspected.

## 3. Patient-Level Independence & Data Leakage Note

- Explicit patient identifiers (patient IDs, names, dates of birth, accession numbers) were removed during dataset de-identification prior to public release.
- As a result, **image-level splitting cannot guarantee strict patient-level independence** (for example, multiple views or follow-up radiographs of the same patient could fall into different splits).
- In Phase 2, FractureLens will inspect exact and near-duplicate images (e.g., perceptual hashing) and check official splits in `utilities/Fracture Split/` if present.

## 4. Download & Placement Instructions

1. Download `FracAtlas.zip` from https://figshare.com/articles/dataset/The_dataset/22363012.
2. Extract it so that `dataset.csv` is located at:
   `data/FracAtlas/dataset.csv`
3. Run the Phase 1 dataset inspector:
   ```powershell
   python scripts/inspect_dataset.py --data-root data/FracAtlas --output reports/dataset_inspection.json
   ```

## 5. Pretrained Model Weights Provenance & Licensing

- **Model:** `torchvision.models.efficientnet_b0`
- **Weights:** `EfficientNet_B0_Weights.IMAGENET1K_V1` (downloaded automatically by Torchvision on first use; never committed to Git).
- **Code License:** Torchvision source code is licensed under **BSD-3-Clause**.
- **Weights License Note:** `IMAGENET1K_V1` weights are pretrained on ImageNet-1K. Per Torchvision's notice, pretrained weights may carry terms derived from their training dataset (ImageNet terms traditionally target non-commercial research and educational use). Verify legal compliance before any commercial deployment.
