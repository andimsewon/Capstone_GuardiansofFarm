<p><img src="./assets/portfolio-banner.svg" width="100%" alt="Guardians of Farm" /></p>

# Guardians of Farm

**Agricultural computer vision · Industry–academic capstone, 2024**

Batch inference for leaf and diseased-leaf detection. The script loads a local YOLO checkpoint, counts detections, and writes annotated images with a rule-based health indicator.

[Project case study](https://andimsewon.github.io/guardians-of-farm-project.html) · [한국어 자료](./README_KOR) · [Inference code](./detector.py)

## At a glance

| Component | Included implementation |
| :--- | :--- |
| Detector | Ultralytics YOLO, loaded from `best.pt` |
| Input | PNG, JPG, and JPEG files in `chocomint/` |
| Post-processing | Class counts and healthy-leaf ratio |
| Output | Annotated images in `chocomint_result/` |
| Dependencies | Ultralytics and OpenCV |

## Example input

<img src="./chocomint/Client1_20240915015039.png" width="560" alt="Included smart-farm image used as input to the detector" />

This is an **input image**. Run the script to generate annotated detections.

## Architecture

```mermaid
flowchart TD
    A["Images in chocomint/"] --> B["YOLO checkpoint: best.pt"]
    B --> C["Boxes, labels, and class counts"]
    C --> D["Healthy-leaf ratio"]
    D --> E["Rule-based status overlay"]
    C --> F["Annotated image"]
    E --> F
```

The two named categories in the script are `leaf` and `diseased_leaf`. Class names are taken from the checkpoint. Confidence filtering is set to **0.25**.

## Quick start

From a Python environment compatible with Ultralytics:

```bash
git clone https://github.com/andimsewon/Capstone_GuardiansofFarm.git
cd Capstone_GuardiansofFarm
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python detector.py
```

On Windows, activate with `.venv\Scripts\activate` instead. Run from the repository root so `best.pt` and `chocomint/` resolve correctly.

The current script is configured through constants in [detector.py](./detector.py); it does not expose CLI flags. To use different images, change `input_folder` or replace the input directory contents.

## Output interpretation

The overlay uses the count of `leaf` detections divided by the combined count of `leaf` and `diseased_leaf`, multiplied by 100.

| Healthy-leaf ratio | Displayed status |
| :--- | :--- |
| 80% or higher | Normal |
| 60% to below 80% | Caution |
| 40% to below 60% | Warning |
| 20% to below 40% | Danger |
| Below 20% | Critical |

**Edge case:** no detections produce a ratio of zero and therefore a “Critical” overlay in the current implementation. Treat this as a missing-detection case rather than a crop diagnosis. Ratios depend on model detections and are not calibrated agronomic assessments.

The script writes image files; JSON metadata, CSV time series, webcam streaming, and CLI batch-size options are not implemented.

## Evaluation & scope

This repository publishes inference code, a checkpoint, and example input images. It does not contain a training pipeline, labelled evaluation split, or machine-readable benchmark outputs. Earlier README performance figures cannot be reproduced from these artifacts alone and are not presented here as verified benchmark results.

To establish a reproducible benchmark, the next useful artifacts are a dataset manifest, held-out labels, checkpoint/training metadata, and the evaluation command with saved per-class metrics.

## Code map

- [detector.py](./detector.py): inference, counting, overlay, image saving
- [requirements.txt](./requirements.txt): installable runtime packages
- [best.pt](./best.pt): supplied detector checkpoint
- [chocomint/](./chocomint/): example inputs

See the [portfolio](https://andimsewon.github.io) for related vision and agricultural technology work.
