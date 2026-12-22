# FractureLens

**Explainable AI for Bone Fracture Detection in Musculoskeletal X-ray Images**

> **Research Disclaimer:** FractureLens is an educational computer vision research prototype built on the public FracAtlas dataset. It is **not** a clinical diagnostic system and must **not** be used for patient care or medical decision-making.

## Status

Currently completed **Phase 2: Dataset processing and preprocessing** (awaiting verification before Phase 3).

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Repository setup and dataset inspection | Done |
| 2 | Dataset processing and preprocessing | Done (unit-tested on synthetic fixtures; awaiting real FracAtlas run) |
| 3 | EfficientNet-B0 implementation | Pending |
| 4 | Training integration with Google Colab | Pending |
| 5 | Evaluation and threshold selection | Pending |
| 6 | Grad-CAM explainability | Pending |
| 7 | FastAPI inference service | Pending |
| 8 | Streamlit research dashboard | Pending |
| 9 | Testing and full documentation | Pending |
| 10 | Docker and final verification | Pending |

## Planned Architecture

```mermaid
flowchart LR
    A["FracAtlas X-ray Dataset"] --> B["Dataset Inspection & Preparation"]
    B --> C["Deterministic Preprocessing (224x224, RGB, ImageNet norm)"]
    C --> D["EfficientNet-B0 Two-Stage Transfer Learning"]
    D --> E["Validation Threshold Selection & Test Evaluation"]
    D --> F["Grad-CAM Explainability"]
    E --> G["FastAPI Service"]
    F --> G
    G --> H["Streamlit Research Dashboard"]
```

## Phase 1 Quickstart

```powershell
# Inspect the local FracAtlas directory (after extracting it to data/FracAtlas)
python scripts/inspect_dataset.py --data-root data/FracAtlas --output reports/dataset_inspection.json

# Run Phase 1 tests
pytest
```

See [data/README.md](data/README.md) for FracAtlas download instructions, citation, licensing, and the pretrained weights licensing notice.
