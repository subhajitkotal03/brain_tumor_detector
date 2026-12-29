"""
Simple Flask web app for Brain Tumor MRI Detection.

Supports two trained models from this project:
1. Xception classifier (4 classes: glioma, meningioma, notumor, pituitary)
2. YOLOv11n detector (single class: tumor bounding boxes)
"""

import base64
import io
import json
import os
from pathlib import Path

# Use PyTorch as the Keras 3 backend so GPU acceleration works on Windows
os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Paths to your trained models
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

XCEPTION_MODEL_PATH = MODELS_DIR / "xception_brain_tumor_2026-12-18_14-12-28.keras"
XCEPTION_LABELS_PATH = MODELS_DIR / "xception_brain_tumor_2026-12-18_14-12-28_classes.json"
YOLO_MODEL_PATH = MODELS_DIR / "N_data_BT_Detection_2026-12-17_11-48-53.pt"

# Friendly descriptions shown alongside Xception predictions
CLASS_LABELS_DISPLAY = {
    "glioma": "Glioma Tumor",
    "meningioma": "Meningioma Tumor",
    "notumor": "No Tumor",
    "pituitary": "Pituitary Tumor",
}

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
MAX_UPLOAD_MB = 15

# ---------------------------------------------------------------------------
# Flask app setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

# Lazy-loaded model cache (loaded only when first requested)
_xception_model = None
_xception_classes = None
_yolo_model = None


def get_device_label() -> str:
    """Return a short readable string describing the active compute device."""
    if torch.cuda.is_available():
        return f"GPU ({torch.cuda.get_device_name(0)})"
    return "CPU"


def load_xception():
    """Load the saved Xception Keras model and its class mapping once."""
    global _xception_model, _xception_classes

    if _xception_model is not None:
        return _xception_model, _xception_classes

    if not XCEPTION_MODEL_PATH.exists():
        raise FileNotFoundError(f"Xception model not found: {XCEPTION_MODEL_PATH}")
    if not XCEPTION_LABELS_PATH.exists():
        raise FileNotFoundError(f"Xception labels file not found: {XCEPTION_LABELS_PATH}")

    import keras

    # Match the mixed_float16 policy used during training
    keras.mixed_precision.set_global_policy("mixed_float16")

    with open(XCEPTION_LABELS_PATH, "r", encoding="utf-8") as f:
        class_dict = json.load(f)

    # Sort class names by their numeric index (0, 1, 2, 3)
    _xception_classes = [name for name, _ in sorted(class_dict.items(), key=lambda item: item[1])]
    _xception_model = keras.models.load_model(str(XCEPTION_MODEL_PATH))

    return _xception_model, _xception_classes


def load_yolo():
    """Load the saved YOLOv11n detection model once."""
    global _yolo_model

    if _yolo_model is not None:
        return _yolo_model

    if not YOLO_MODEL_PATH.exists():
        raise FileNotFoundError(f"YOLOv11n model not found: {YOLO_MODEL_PATH}")

    from ultralytics import YOLO

    _yolo_model = YOLO(str(YOLO_MODEL_PATH))
    return _yolo_model


def image_to_data_url(pil_image: Image.Image) -> str:
    """Convert a PIL image into a base64 PNG data URL for the browser."""
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def run_xception_inference(pil_image: Image.Image) -> dict:
    """Run 4-class brain tumor classification using Xception."""
    model, classes = load_xception()

    # Same preprocessing as brain-tumor-mri-accuracy-99.ipynb
    resized = pil_image.convert("RGB").resize((299, 299))
    img_array = np.asarray(resized, dtype="float32") / 255.0
    batch = np.expand_dims(img_array, axis=0)

    # Direct forward pass avoids Keras model.predict() DataAdapter startup overhead
    with torch.no_grad():
        preds_tensor = model(batch, training=False)
    if hasattr(preds_tensor, "detach"):
        preds = preds_tensor.detach().cpu().numpy()[0]
    else:
        preds = np.asarray(preds_tensor)[0]
    probs = [float(p) for p in preds]

    top_idx = int(np.argmax(probs))
    predicted_class = classes[top_idx]
    confidence = probs[top_idx]
    has_tumor = predicted_class.lower() != "notumor"

    # Build a sorted list of class probabilities for easy chart rendering
    probabilities = [
        {
            "key": name,
            "label": CLASS_LABELS_DISPLAY.get(name, name),
            "probability": round(prob, 4),
            "percent": round(prob * 100, 2),
        }
        for name, prob in zip(classes, probs)
    ]
    probabilities.sort(key=lambda item: item["probability"], reverse=True)

    return {
        "model_name": "Xception Classifier",
        "model_file": XCEPTION_MODEL_PATH.name,
        "has_tumor": has_tumor,
        "predicted_class": predicted_class,
        "predicted_label": CLASS_LABELS_DISPLAY.get(predicted_class, predicted_class),
        "confidence": round(confidence, 4),
        "confidence_percent": round(confidence * 100, 2),
        "probabilities": probabilities,
    }


def draw_boxes_on_image(pil_image: Image.Image, boxes: list) -> Image.Image:
    """Draw clean bounding boxes and confidence tags onto a copy of the image."""
    annotated = pil_image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)

    # Scale stroke width slightly with image size so boxes look crisp on any MRI
    stroke = max(2, round(min(annotated.size) / 140))
    font = ImageFont.load_default()

    for idx, box in enumerate(boxes, start=1):
        x1, y1, x2, y2 = box["xyxy"]
        label = f"#{idx} {box['class']} {box['confidence_percent']:.1f}%"

        # Red-orange highlight for detected tumor regions
        color = "#ef4444"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)

        # Draw readable text background above the box (or inside if near top edge)
        text_bbox = draw.textbbox((0, 0), label, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        pad = 3
        ty1 = y1 - th - pad * 2 if y1 - th - pad * 2 >= 0 else y1
        draw.rectangle([x1, ty1, x1 + tw + pad * 2, ty1 + th + pad * 2], fill=color)
        draw.text((x1 + pad, ty1 + pad), label, fill="#ffffff", font=font)

    return annotated


def run_yolo_inference(pil_image: Image.Image, conf_threshold: float) -> dict:
    """Run single-class tumor bounding-box detection using YOLOv11n."""
    model = load_yolo()
    rgb_image = pil_image.convert("RGB")

    device = 0 if torch.cuda.is_available() else "cpu"
    results = model.predict(
        source=rgb_image,
        imgsz=256,
        conf=conf_threshold,
        device=device,
        verbose=False,
    )

    result = results[0]
    boxes = []

    if result.boxes is not None and len(result.boxes) > 0:
        names = result.names or {0: "tumor"}
        for b in result.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            conf = float(b.conf[0].item())
            cls_id = int(b.cls[0].item())
            cls_name = names.get(cls_id, "tumor")
            boxes.append(
                {
                    "class": cls_name,
                    "confidence": round(conf, 4),
                    "confidence_percent": round(conf * 100, 2),
                    "xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                }
            )

        # Sort highest confidence first
        boxes.sort(key=lambda item: item["confidence"], reverse=True)

    annotated_img = draw_boxes_on_image(rgb_image, boxes) if boxes else rgb_image
    top_conf = boxes[0]["confidence_percent"] if boxes else 0.0

    return {
        "model_name": "YOLOv11n Detector",
        "model_file": YOLO_MODEL_PATH.name,
        "has_tumor": len(boxes) > 0,
        "num_detections": len(boxes),
        "confidence_threshold": round(conf_threshold, 2),
        "top_confidence_percent": top_conf,
        "boxes": boxes,
        "annotated_image": image_to_data_url(annotated_img),
    }


def is_allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def status():
    return jsonify(
        {
            "device": get_device_label(),
            "xception": {
                "available": XCEPTION_MODEL_PATH.exists() and XCEPTION_LABELS_PATH.exists(),
                "loaded": _xception_model is not None,
                "file": XCEPTION_MODEL_PATH.name,
            },
            "yolo": {
                "available": YOLO_MODEL_PATH.exists(),
                "loaded": _yolo_model is not None,
                "file": YOLO_MODEL_PATH.name,
            },
        }
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Please select an image file."}), 400

    if not is_allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Upload PNG, JPG, JPEG, WEBP, or BMP."}), 400

    mode = request.form.get("mode", "both").lower()
    if mode not in {"both", "xception", "yolo"}:
        return jsonify({"error": "Invalid mode. Choose 'both', 'xception', or 'yolo'."}), 400

    try:
        conf_threshold = float(request.form.get("conf", "0.25"))
        conf_threshold = max(0.05, min(0.95, conf_threshold))
    except ValueError:
        conf_threshold = 0.25

    try:
        pil_image = Image.open(file.stream)
        pil_image.load()
    except Exception:
        return jsonify({"error": "Could not read the uploaded image. It may be corrupted."}), 400

    response = {
        "mode": mode,
        "device": get_device_label(),
        "image_size": {"width": pil_image.width, "height": pil_image.height},
        "xception": None,
        "yolo": None,
    }

    try:
        if mode in {"both", "xception"}:
            response["xception"] = run_xception_inference(pil_image)

        if mode in {"both", "yolo"}:
            response["yolo"] = run_yolo_inference(pil_image, conf_threshold)
    except Exception as exc:
        return jsonify({"error": f"Model inference failed: {exc}"}), 500

    return jsonify(response)


def preload_models():
    """Load and warm up both models at server startup so browser predictions are fast."""
    dummy = Image.new("RGB", (299, 299), color=(0, 0, 0))
    if XCEPTION_MODEL_PATH.exists() and XCEPTION_LABELS_PATH.exists():
        print("Loading Xception model...")
        run_xception_inference(dummy)
    if YOLO_MODEL_PATH.exists():
        print("Loading YOLOv11n model...")
        run_yolo_inference(dummy, conf_threshold=0.25)
    print("Models ready!")


if __name__ == "__main__":
    print(f"Starting Brain Tumor Detection server on http://127.0.0.1:5000")
    print(f"Compute device: {get_device_label()}")
    preload_models()
    app.run(host="127.0.0.1", port=5000, debug=False)
