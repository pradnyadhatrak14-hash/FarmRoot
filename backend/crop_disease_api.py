from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
from PIL import Image
import io
import os

app = Flask(__name__)
CORS(app)

# Load model once at startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), "crop_leaf_disease_model.h5")
model = tf.keras.models.load_model(MODEL_PATH)

# Class labels (order must match training)
CLASS_NAMES = [
    "Bacterial Spot",
    "Early Blight",
    "Leaf Mold",
    "Target Spot",
    "Healthy",
]

# Descriptions shown in the UI
DISEASE_INFO = {
    "Bacterial Spot": {
        "description": "Bacterial spot causes small, water-soaked lesions on leaves that turn brown with yellow halos. It spreads rapidly in warm, wet conditions.",
        "treatment": "Apply copper-based bactericides. Remove affected plant parts. Avoid overhead irrigation. Ensure proper plant spacing for airflow.",
        "severity": "high",
    },
    "Early Blight": {
        "description": "Early blight is a fungal disease causing dark brown spots with concentric rings on older leaves, leading to yellowing and defoliation.",
        "treatment": "Apply fungicides containing chlorothalonil or mancozeb. Remove infected leaves. Practice crop rotation and avoid wetting foliage.",
        "severity": "medium",
    },
    "Leaf Mold": {
        "description": "Leaf mold appears as pale green or yellow spots on the upper leaf surface with olive-green to grayish-purple mold growth on the underside.",
        "treatment": "Improve ventilation, reduce humidity. Apply fungicides like copper oxychloride. Remove heavily infected leaves promptly.",
        "severity": "medium",
    },
    "Target Spot": {
        "description": "Target spot causes circular, brown lesions with concentric rings resembling a target. It affects leaves, stems, and fruit.",
        "treatment": "Apply fungicides such as azoxystrobin or chlorothalonil. Remove infected debris. Rotate crops and maintain dry foliage.",
        "severity": "medium",
    },
    "Healthy": {
        "description": "The leaf appears healthy with no visible signs of disease or pest damage. Continue regular crop monitoring.",
        "treatment": "Maintain regular watering schedules, balanced fertilization, and routine inspection to keep plants healthy.",
        "severity": "none",
    },
}


def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((256, 256))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    image_bytes = file.read()

    try:
        input_arr = preprocess_image(image_bytes)
        preds = model.predict(input_arr)[0]
        class_idx = int(np.argmax(preds))
        confidence = float(preds[class_idx]) * 100

        disease = CLASS_NAMES[class_idx]
        info = DISEASE_INFO[disease]

        all_predictions = [
            {"label": CLASS_NAMES[i], "confidence": round(float(preds[i]) * 100, 2)}
            for i in range(len(CLASS_NAMES))
        ]
        all_predictions.sort(key=lambda x: x["confidence"], reverse=True)

        return jsonify(
            {
                "disease": disease,
                "confidence": round(confidence, 2),
                "description": info["description"],
                "treatment": info["treatment"],
                "severity": info["severity"],
                "all_predictions": all_predictions,
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
