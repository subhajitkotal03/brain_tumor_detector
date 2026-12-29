# Brain Tumor MRI Detector

A deep learning project for detecting and classifying brain tumors from MRI scans. It combines two trained models behind a clean, local Flask web interface:

1. **Xception Classifier** — 4-class classification (`glioma`, `meningioma`, `notumor`, `pituitary`).
2. **YOLOv11n Detector** — Single-class bounding-box localization (`tumor`).

> **Medical Disclaimer:** This project is for educational and research purposes only. It is not a certified medical diagnostic tool and should not replace evaluation by a qualified healthcare professional.

---

## Project Structure

```text
brain_tumor_detector/
├── web_app/
│   ├── app.py                  # Flask server and inference endpoints
│   ├── templates/
│   │   └── index.html          # Web UI template
│   └── static/
│       ├── app.js              # Frontend logic (upload, mode switch, rendering)
│       └── style.css           # Styling
├── models/
│   ├── xception_brain_tumor_*_classes.json   # Class index mapping (tracked)
│   ├── xception_brain_tumor_*.keras          # Trained Xception weights (ignored)
│   └── N_data_BT_Detection_*.pt              # Trained YOLOv11n weights (ignored)
├── brain-tumor-mri-accuracy-99.ipynb         # Xception training notebook
├── BT_Detection.ipynb                        # Brain tumor detection notebook
├── N-data-BT-Detection.ipynb                 # YOLOv11n training notebook
├── dataset/                                  # 4-class MRI dataset (ignored)
├── N-dataset/                                # YOLO-format BraTS dataset (ignored)
├── runs/                                     # Ultralytics training logs/outputs (ignored)
├── .gitignore
└── README.md
```

---

## Features

- **Dual-Model Inference:** Run **Both Models**, **Xception only**, or **YOLOv11n only** from the web UI.
- **Interactive Thresholding:** Adjust the YOLOv11n confidence threshold (`0.05`–`0.95`) on the fly.
- **Annotated Output:** Displays bounding boxes with confidence tags directly on the uploaded MRI image.
- **Class Probabilities:** Visualizes sorted softmax probabilities for all 4 tumor classes.
- **GPU Acceleration:** Uses PyTorch as the Keras 3 backend (`KERAS_BACKEND=torch`) with automatic CUDA detection when available, falling back to CPU.

---

## Getting Started

### 1. Prerequisites

- Python 3.10+
- (Optional) NVIDIA GPU with CUDA for faster inference

### 2. Install Dependencies

Create a virtual environment and install the required packages:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install flask numpy pillow torch torchvision keras ultralytics
```

### 3. Add Datasets & Model Weights

Datasets, sample images, training runs, and large model weight files (`.keras`, `.pt`, `.h5`) are excluded from Git via `.gitignore`.

To run the web app, place your trained model files in `models/`:

```text
models/
├── xception_brain_tumor_2026-12-18_14-12-28.keras
├── xception_brain_tumor_2026-12-18_14-12-28_classes.json
└── N_data_BT_Detection_2026-12-17_11-48-53.pt
```

If you retrain the models with the notebooks:
- Place the 4-class MRI dataset in `dataset/Training` and `dataset/Testing` (`glioma`, `meningioma`, `notumor`, `pituitary`).
- Place the YOLO-format dataset in `N-dataset/` (`images/train`, `images/val`, `labels/train`, `labels/val`, and `dataset.yaml`).
- Update the model filenames in `web_app/app.py` (`XCEPTION_MODEL_PATH`, `XCEPTION_LABELS_PATH`, `YOLO_MODEL_PATH`) if needed.

### 4. Run the Web App

```bash
python web_app/app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

Both models are preloaded at startup to keep browser predictions fast.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the web UI |
| `GET` | `/api/status` | Returns active compute device and model availability/load status |
| `POST` | `/api/predict` | Accepts `multipart/form-data` with `image` (required), `mode` (`both`, `xception`, `yolo`), and `conf` (`0.05`–`0.95`) |

Supported upload formats: `PNG`, `JPG`, `JPEG`, `WEBP`, `BMP` (max 15 MB).

---

## What Is Ignored in Git

The included `.gitignore` excludes:
- `dataset/` and `N-dataset/` directories, plus YOLO `*.cache` files
- Loose/test images (`*.jpg`, `*.jpeg`, `*.png`, `*.webp`, `*.bmp`, `*.gif`, `*.tif`, `*.tiff`, `*.svg`)
- Training artifacts in `runs/`
- Large model weight files (`*.h5`, `*.keras`, `*.pt`, `*.pth`, `*.onnx`, `*.ckpt`, `*.pb`) while keeping `models/*_classes.json`
- Python caches, virtual environments, Jupyter checkpoints, logs, and IDE/OS files
