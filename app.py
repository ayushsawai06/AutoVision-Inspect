import base64
import hashlib
import hmac
import io
import logging
import os
import re
import threading
import warnings
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError

# Ultralytics patches Image.open for optional HEIF support; retain Pillow's decoder
# so invalid uploads never trigger runtime package installation.
_pil_image_open = Image.open
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

from ultralytics import YOLO


logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = {
    "JPEG": {"jpg", "jpeg"},
    "PNG": {"png"},
    "BMP": {"bmp"},
}
DAMAGE_CLASSES = {
    0: "Front-Windscreen-Damage",
    1: "Headlight-Damage",
    2: "Major-Rear-Bumper-Dent",
    3: "Rear-Windscreen-Damage",
    4: "RunningBoard-Dent",
    5: "Sidemirror-Damage",
    6: "SignalLight-Damage",
    7: "Taillight-Damage",
    8: "Bonnet-Dent",
    9: "Door-Dent",
    10: "Door-Scratch",
    11: "Fender-Dent",
    12: "Front-Bumper-Dent",
    13: "Front-Bumper-Scratch",
    14: "Bodypanel-Dent",
    15: "Paint-Chip",
    16: "Paint-Trace",
    17: "Pillar-Dent",
    18: "Quarterpanel-Dent",
    19: "Rear-Bumper-Dent",
    20: "Rear-Bumper-Scratch",
    21: "Roof-Dent",
}


def _positive_int_setting(name, default):
    value = int(os.getenv(name, str(default)))
    if value <= 0:
        raise ValueError("{} must be a positive integer".format(name))
    return value


def _float_setting(name, default, minimum, maximum):
    value = float(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError("{} must be between {} and {}".format(name, minimum, maximum))
    return value


def _model_label(model, class_id):
    names = getattr(model, "names", {})
    if isinstance(names, dict):
        label = names.get(class_id)
    elif isinstance(names, (list, tuple)) and class_id < len(names):
        label = names[class_id]
    else:
        label = None
    return str(label) if label is not None else DAMAGE_CLASSES.get(
        class_id, "class-{}".format(class_id)
    )


def _verify_model_checksum(model_path):
    expected = os.getenv("MODEL_SHA256")
    if not expected:
        logger.warning("MODEL_SHA256 is unset; loading the configured trusted checkpoint without verification")
        return
    expected = expected.strip().lower()
    if re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError("MODEL_SHA256 must be a 64-character hexadecimal SHA-256 digest")

    digest = hashlib.sha256()
    with model_path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    if not hmac.compare_digest(digest.hexdigest(), expected):
        raise ValueError("YOLO checkpoint SHA-256 does not match MODEL_SHA256")
    logger.info("YOLO checkpoint SHA-256 verified")


def _decode_image(upload, max_image_bytes, max_image_pixels):
    if not upload or not upload.filename:
        raise ValueError("No file selected")

    extension = Path(upload.filename).suffix.lower().lstrip(".")
    if extension not in {ext for extensions in SUPPORTED_FORMATS.values() for ext in extensions}:
        raise ValueError("Unsupported image type. Use JPG, PNG, or BMP.")

    image_bytes = upload.stream.read(max_image_bytes + 1)
    if not image_bytes:
        raise ValueError("Uploaded file is empty")
    if len(image_bytes) > max_image_bytes:
        raise ValueError("Image exceeds the maximum upload size")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with _pil_image_open(io.BytesIO(image_bytes)) as source:
                allowed_extensions = SUPPORTED_FORMATS.get(source.format)
                if not allowed_extensions or extension not in allowed_extensions:
                    raise ValueError("File extension does not match the image format")
                if source.width * source.height > max_image_pixels:
                    raise ValueError("Image dimensions exceed the maximum pixel count")
                source.load()
                image = ImageOps.exif_transpose(source).convert("RGB")
    except (
        UnidentifiedImageError,
        OSError,
        ImportError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise ValueError("Uploaded file is not a valid supported image") from exc
    return image


def detect_damage_yolo(image, model, model_lock, settings):
    detections = []
    image_bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

    with model_lock:
        results = model.predict(
            source=image_bgr,
            device=settings["MODEL_DEVICE"],
            conf=settings["MODEL_CONFIDENCE"],
            imgsz=settings["MODEL_IMAGE_SIZE"],
            max_det=settings["MODEL_MAX_DETECTIONS"],
            verbose=False,
        )

    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                "class_id": class_id,
                "class": _model_label(model, class_id),
                "confidence": round(confidence, 4),
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
            })
    return detections


def draw_detections(image, detections):
    image_bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        label = "{} {:.2f}".format(detection["class"], detection["confidence"])
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            image_bgr, label, (x1, max(y1 - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2,
        )
    return Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))


def get_mechanic_advice(damage_types):
    if not damage_types:
        return "No visible damage detected."
    model_name = os.getenv("OLLAMA_MODEL")
    if not model_name:
        return "Mechanic advice is not configured. Review the detected damage with a qualified technician."

    prompt = (
        "You are an automotive mechanic. Based only on these visually detected "
        "damage labels, provide cautious repair considerations and safety tips. "
        "Do not claim certainty, quote a definitive price, or advise driving an "
        "unsafe vehicle.\n\nDetected labels:\n{}".format(
            "\n".join("- {}".format(label) for label in damage_types)
        )
    )
    try:
        import ollama

        response = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2, "num_predict": 300},
        )
        return response["message"]["content"]
    except Exception:
        logger.exception("Optional mechanic-advice provider failed")
        return "Mechanic advice is temporarily unavailable."


def create_app(model=None):
    max_image_bytes = _positive_int_setting("MAX_IMAGE_BYTES", 10 * 1024 * 1024)
    max_image_pixels = _positive_int_setting("MAX_IMAGE_PIXELS", 20_000_000)
    model_path = Path(os.getenv("MODEL_PATH", str(Path(__file__).with_name("best.pt"))))
    api_username = os.getenv("API_USERNAME")
    api_password = os.getenv("API_PASSWORD")
    if bool(api_username) != bool(api_password):
        raise ValueError("API_USERNAME and API_PASSWORD must be configured together")
    if api_password and len(api_password) < 16:
        raise ValueError("API_PASSWORD must contain at least 16 characters")

    settings = {
        "MODEL_DEVICE": os.getenv("MODEL_DEVICE", "cpu"),
        "MODEL_CONFIDENCE": _float_setting("MODEL_CONFIDENCE", 0.25, 0.0, 1.0),
        "MODEL_IMAGE_SIZE": _positive_int_setting("MODEL_IMAGE_SIZE", 640),
        "MODEL_MAX_DETECTIONS": _positive_int_setting("MODEL_MAX_DETECTIONS", 100),
    }

    if model is None:
        if not model_path.is_file():
            raise FileNotFoundError("YOLO model file not found: {}".format(model_path))
        _verify_model_checksum(model_path)
        logger.info("Loading YOLO model from %s", model_path)
        model = YOLO(str(model_path))
        logger.info("YOLO model loaded")

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = max_image_bytes + 1024 * 1024
    app.extensions["vision_model"] = model
    app.extensions["vision_model_lock"] = threading.Lock()
    app.extensions["vision_settings"] = settings
    app.extensions["max_image_bytes"] = max_image_bytes
    app.extensions["max_image_pixels"] = max_image_pixels
    app.extensions["api_auth"] = (
        (api_username, api_password) if api_username and api_password else None
    )
    if app.extensions["api_auth"] is None:
        logger.warning("HTTP Basic authentication is disabled")

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify({"success": False, "error": "Request exceeds the maximum upload size"}), 413

    @app.before_request
    def require_authentication():
        if request.endpoint in {"liveness", "readiness"}:
            return None
        credentials = app.extensions["api_auth"]
        if credentials is None:
            return None

        supplied = request.authorization
        valid = (
            supplied is not None
            and supplied.type.lower() == "basic"
            and hmac.compare_digest(
                (supplied.username or "").encode("utf-8"),
                credentials[0].encode("utf-8"),
            )
            and hmac.compare_digest(
                (supplied.password or "").encode("utf-8"),
                credentials[1].encode("utf-8"),
            )
        )
        if valid:
            return None
        return (
            jsonify({"success": False, "error": "Authentication required"}),
            401,
            {"WWW-Authenticate": 'Basic realm="AutoVision Inspect"'},
        )

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/health/live")
    def liveness():
        return jsonify({"status": "ok"})

    @app.route("/health/ready")
    def readiness():
        if app.extensions.get("vision_model") is None:
            return jsonify({"status": "not_ready"}), 503
        return jsonify({"status": "ready"})

    @app.route("/api/v1/detect", methods=["POST"])
    @app.route("/detect", methods=["POST"])
    def detect():
        if "file" not in request.files:
            return jsonify({"success": False, "error": "No file uploaded"}), 400
        try:
            image = _decode_image(
                request.files["file"],
                app.extensions["max_image_bytes"],
                max_image_pixels,
            )
            detections = detect_damage_yolo(
                image,
                app.extensions["vision_model"],
                app.extensions["vision_model_lock"],
                settings,
            )
            damage_types = sorted({item["class"] for item in detections})
            result_image = draw_detections(image, detections)
            output = io.BytesIO()
            result_image.save(output, format="JPEG", quality=90, optimize=True)
            return jsonify({
                "success": True,
                "detections": detections,
                "damage_types": damage_types,
                "mechanic_advice": get_mechanic_advice(damage_types),
                "image_data": base64.b64encode(output.getvalue()).decode("ascii"),
            })
        except ValueError as exc:
            return jsonify({"success": False, "error": str(exc)}), 400
        except Exception:
            logger.exception("Image inference failed")
            return jsonify({"success": False, "error": "Image inference failed"}), 500

    return app


app = create_app()


if __name__ == "__main__":
    from waitress import serve

    port = _positive_int_setting("PORT", 5000)
    serve(app, host="0.0.0.0", port=port)
