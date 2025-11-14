# ==============================================================================
# 1. IMPORTS
# ==============================================================================
import os
import io
import json
import uuid
import requests
import numpy as np
import tensorflow as tf
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.preprocessing import image


# ==============================================================================
# 2. CONFIGURATION
# ==============================================================================

# --- File Paths ---
LOCAL_MODEL_PATH = 'greenly.h5'
CLASS_INDICES_PATH = 'class_indices.json'
FEEDBACK_DIR = 'feedback_images'

# --- OpenRouter API Configuration ---
OPENROUTER_API_KEY ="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"     # <--- REPLACE THIS
OPENROUTER_MODEL = "meta-llama/llama-3.1-8b-instruct"    # free & accurate


# ==============================================================================
# 3. INITIALIZE FLASK APP & LOAD MODELS
# ==============================================================================
app = Flask(__name__)
CORS(app)

local_model = None
class_names = None


def load_local_model():
    """Loads the custom-trained local model."""
    global local_model, class_names

    try:
        if os.path.exists(LOCAL_MODEL_PATH) and os.path.exists(CLASS_INDICES_PATH):
            local_model = tf.keras.models.load_model(LOCAL_MODEL_PATH, compile=False)

            with open(CLASS_INDICES_PATH, 'r') as f:
                class_indices = json.load(f)

            class_names = {v: k for k, v in class_indices.items()}

            print("--- Local classification model loaded successfully. ---")

        else:
            print("--- WARNING: Local model or class indices file not found. ---")

    except Exception as e:
        print(f"--- ERROR loading local model: {e} ---")


# ==============================================================================
# 4. HELPER FUNCTIONS
# ==============================================================================

def preprocess_image(img_bytes):
    """Preprocess input image for local TensorFlow model."""
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array /= 255.0
    return np.expand_dims(img_array, axis=0)


def get_enhanced_analysis(initial_diagnosis):
    """
    Sends the diagnosis to OpenRouter for advanced analysis.
    """

    if not OPENROUTER_API_KEY:
        return "AI analysis unavailable because OpenRouter API key is missing."

    messages = [
        {
            "role": "system",
            "content": (
                "You are Greenly.AI, an expert agronomist.\n"
                "Analyze plant diseases and provide structured recommendations.\n"
                "Include:\n"
                "- Acknowledgement of diagnosis\n"
                "- Detailed explanation\n"
                "- Treatment plan\n"
                "- Prevention measures\n"
                "Use clean Markdown format."
            )
        },
        {
            "role": "user",
            "content": (
                f"Initial Diagnosis:\n"
                f"- Condition: {initial_diagnosis['condition']}\n"
                f"- Severity: {initial_diagnosis['severity']}\n"
                f"- Confidence: {initial_diagnosis['confidence']}\n\n"
                "Provide a detailed analysis."
            )
        }
    ]

    try:
        print(f"--- Calling OpenRouter for enhanced analysis of: {initial_diagnosis['condition']} ---")

        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": OPENROUTER_MODEL,
                "messages": messages,
                "max_tokens": 650
            },
            timeout=90
        )

        response.raise_for_status()
        data = response.json()

        ai_text = data["choices"][0]["message"]["content"]
        print("--- OpenRouter analysis successful ---")

        return ai_text

    except Exception as e:
        print(f"--- ERROR calling OpenRouter API: {e} ---")
        return "Enhanced AI analysis unavailable. Please check server logs."


# ==============================================================================
# 5. API ENDPOINTS
# ==============================================================================

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['file']

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        img_bytes = file.read()

        # --- 1. Initial Prediction (Local Model) ---
        if not local_model:
            return jsonify({"error": "Local model not loaded."}), 500

        processed_img = preprocess_image(img_bytes)
        predictions = local_model.predict(processed_img, verbose=0)

        predicted_index = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]))
        predicted_class = class_names.get(predicted_index, "Unknown")

        # Split disease + severity
        parts = predicted_class.rsplit('_', 1)
        disease = parts[0].replace('_', ' ').title()
        severity = parts[1].title() if len(parts) > 1 else "N/A"

        initial_diagnosis = {
            "condition": disease,
            "severity": severity,
            "confidence": f"{confidence:.2%}"
        }

        # --- 2. Enhanced AI Analysis (OpenRouter) ---
        enhanced_analysis = get_enhanced_analysis(initial_diagnosis)

        # --- 3. Store image for feedback ---
        prediction_id = str(uuid.uuid4())
        os.makedirs(FEEDBACK_DIR, exist_ok=True)

        temp_image_path = os.path.join(FEEDBACK_DIR, f"{prediction_id}.jpg")
        with open(temp_image_path, "wb") as f:
            f.write(img_bytes)

        return jsonify({
            "initial_diagnosis": initial_diagnosis,
            "enhanced_analysis": enhanced_analysis,
            "prediction_id": prediction_id
        })

    except Exception as e:
        print(f"--- Error in /predict: {e} ---")
        return jsonify({"error": "Internal server error occurred."}), 500


@app.route('/feedback', methods=['POST'])
def feedback():
    data = request.json
    prediction_id = data.get("prediction_id")
    is_correct = data.get("is_correct")

    if not prediction_id:
        return jsonify({"status": "error", "message": "Missing prediction_id"}), 400

    temp_path = os.path.join(FEEDBACK_DIR, f"{prediction_id}.jpg")

    if os.path.exists(temp_path):
        folder = "correct" if is_correct else "incorrect"
        target_dir = os.path.join(FEEDBACK_DIR, folder)
        os.makedirs(target_dir, exist_ok=True)

        os.rename(temp_path, os.path.join(target_dir, f"{prediction_id}.jpg"))

        return jsonify({"status": "ok", "message": "Feedback saved. Thank you!"})

    else:
        return jsonify({"status": "error", "message": "Image not found."}), 404


# ==============================================================================
# 6. RUN SERVER
# ==============================================================================
if __name__ == '__main__':
    print("--- Starting Greenly.AI Server (OpenRouter Version) ---")
    os.makedirs(FEEDBACK_DIR, exist_ok=True)
    load_local_model()
    app.run(host='0.0.0.0', port=5000)
