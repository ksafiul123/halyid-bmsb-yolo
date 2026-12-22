# 🪲 BMSB detection in UAV orchard imagery with YOLO (Haly.ID)

<!-- links -->
[![Hugging Face model](https://img.shields.io/badge/Hugging%20Face-Model-yellow)](https://huggingface.co/ksafiul123/halyid-bmsb-yolo11s) [![Live demo](https://img.shields.io/badge/Hugging%20Face-Live%20demo-blue)](https://huggingface.co/spaces/ksafiul123/bmsb-stink-bug-detector) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25544931.svg)](https://doi.org/10.5281/zenodo.25544931)

**▶ Live demo:** https://huggingface.co/spaces/ksafiul123/bmsb-stink-bug-detector · **Model weights:** https://huggingface.co/ksafiul123/halyid-bmsb-yolo11s · **Cite:** https://doi.org/10.5281/zenodo.25544931
<!-- /links -->

Fine-tuning **Ultralytics yolo11s** to detect adult *Halyomorpha halys* (brown marmorated stink bug), an invasive pest of pear and other fruit crops, in drone images from a commercial pear orchard in Italy (2021–2023).

**Test-set result (all subsets):** mAP50 **0.697** · mAP50-95 **0.367** · precision 0.766 · recall 0.634 · 26.2 ms/img inference

![Sample test predictions](assets/sample_predictions.jpg)

## Dataset
[Haly.ID](https://doi.org/10.5281/zenodo.20431348) (CC BY 4.0) — multi-year, multi-modal BMSB monitoring data. Subsets used: `uav-2021, uav-2022, uav-2023`. Splits follow the dataset's official seed-42 70/20/10 split files.

| Subset | train (img / boxes) | val (img / boxes) | test (img / boxes) |
|---|---|---|---|
| uav-2021 | 457 / 1320 | 131 / 361 | 65 / 185 |
| uav-2022 | 281 / 462 | 80 / 130 | 41 / 69 |
| uav-2023 | 114 / 171 | 32 / 54 | 18 / 27 |

Median object size ≈ **20.1 px** at the 1280px training resolution, so this is a small-object detection problem.

## Method
- Model: `yolo11s.pt` (COCO-pretrained) fine-tuned for 100 epochs (max 100, early-stopping patience 25), image size 1280, batch 8, cosine LR, mosaic off for the last 10 epochs
- Pre-processing: EXIF-corrected images downscaled to a 2048px long side (labels are normalised, so unchanged)
- Hardware: Google Colab GPU; the whole pipeline (Zenodo → Drive → training → this repo) is in `notebooks/`

## Results (held-out test split)
| Subset | Test images | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| all | 124 | 0.766 | 0.634 | 0.697 | 0.367 |
| uav-2021 | 65 | 0.842 | 0.755 | 0.820 | 0.523 |
| uav-2022 | 41 | 0.836 | 0.696 | 0.736 | 0.312 |
| uav-2023 | 18 | 0.436 | 0.518 | 0.379 | 0.197 |

![Training curves](assets/results.png)
![Precision-recall curve](assets/BoxPR_curve.png)
![Confusion matrix](assets/confusion_matrix_normalized.png)

## Use the model
```python
from ultralytics import YOLO
model = YOLO("weights/best.pt")
model.predict("orchard_image.jpg", imgsz=1280, conf=0.25, save=True)
```

## Exported models
| format                  |   size_MB |   mAP50 |   mAP50-95 |   inference_ms_per_img |
|:------------------------|----------:|--------:|-----------:|-----------------------:|
| PyTorch .pt (FP32)      |      19.3 |  0.6974 |     0.3671 |                   27.6 |
| ONNX                    |      38.4 |  0.7052 |     0.3715 |                 1210.2 |
| TensorRT .engine (FP16) |     316.1 |  0.7039 |     0.3647 |                   13.1 |

`weights/halyid_yolo11s_1280.onnx` runs with ONNX Runtime, OpenCV DNN or TensorRT. TensorRT engines are tied to the GPU and TensorRT version they are built on, so build your own:
```bash
yolo export model=weights/best.pt format=engine imgsz=1280 half=True
```

## Limitations & next steps
- Insects occupy only a few pixels: tiled / sliced inference (e.g. SAHI) on full-resolution images is the most promising next step.
- Add the negative (insect-free) archives to measure and reduce false positives.
- Cross-year evaluation (train on 2021–22, test on 2023) to measure robustness to seasonal and camera changes.
- Extend to the stationary-camera subset and fuse with the microclimate time series for population forecasting.

## Citation
Dataset: Almstedt, L., Betti Sorbelli, F., Das, P., Niederprüm, D., Palazzetti, L., Pinotti, C. M., & Wolf, L. (2026). *Haly.ID: A Multi-year Multi-modal Dataset for Halyomorpha halys (BMSB) Monitoring in Pear Orchards (Italy, 2021–2023)* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.20431348

Licence: AGPL-3.0 for code and model weights (following Ultralytics YOLO). Dataset: CC BY 4.0, so credit the Haly.ID authors.

**Author:** MD. Safiul Karim
