import sys
import os

# Add project root to path so we can import from src/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import base64
import io
import numpy as np
import torch

from src.model import DeepfakeDetector
from src.gradcam import load_model, analyse_image_from_pil

# ── App setup ──────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # allows React frontend to talk to this API
# Limit upload size to 10MB
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024

# ── Load model once at startup ─────────────────────────────
# We load the model when the server starts — not on every request
# This means the first request is fast instead of waiting 3 seconds
print("\nLoading model...")
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "best_model_finetuned.pth"
)

try:
    model = load_model(MODEL_PATH)
    print("  Model ready!\n")
except Exception as e:
    print(f"  ERROR loading model: {e}")
    model = None


# ── Helper: numpy array → base64 string ───────────────────
def numpy_to_base64(image_np):
    """
    Convert a numpy image array to base64 string.
    React frontend displays it as: <img src="data:image/jpeg;base64,..." />
    """
    pil_image = Image.fromarray(image_np.astype(np.uint8))
    buffer    = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=85)
    buffer.seek(0)
    b64 = base64.b64encode(buffer.read()).decode("utf-8")
    return b64


# ── Routes ─────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint — lets frontend verify API is running."""
    return jsonify({
        "status" : "ok",
        "model"  : "loaded" if model else "not loaded"
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Main prediction endpoint.

    Expects: multipart/form-data with an 'image' file field
    Returns: JSON with label, confidence, heatmap_base64
    """

    # ── Validate request ───────────────────────────────────
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Check file extension
    allowed = {"jpg", "jpeg", "png", "webp"}
    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in allowed:
        return jsonify({
            "error": f"File type .{ext} not supported. Use jpg, png or webp"
        }), 400

    # ── Process image ──────────────────────────────────────
    try:
        # Read image from upload
        image_bytes = file.read()
        pil_image   = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Run model + generate heatmap
        label, confidence, cam_image = analyse_image_from_pil(
            pil_image, model
        )

        # Convert heatmap to base64 for JSON response
        heatmap_b64 = numpy_to_base64(cam_image)

        # Build response
        return jsonify({
            "label"          : label,
            "confidence"     : round(confidence, 2),
            "is_fake"        : label == "FAKE",
            "heatmap_base64" : heatmap_b64
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
        
@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File too large. Maximum size is 10MB."}), 413
# ── Run server ─────────────────────────────────────────────
if __name__ == "__main__":
    import os
    debug_mode = os.environ.get("FLASK_ENV") != "production"
    app.run(
        host  = "0.0.0.0",
        port  = 5000,
        debug = debug_mode
    )