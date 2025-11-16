from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
import os

app = Flask(__name__)

IMG_SIZE = (160, 160)

# Load models
rf = joblib.load("../models/rf_model.joblib")
le = joblib.load("../models/label_encoder.joblib")
scaler = joblib.load("../models/scaler.joblib")

extractor = MobileNetV2(weights="imagenet", include_top=False, pooling="avg",
                        input_shape=(160, 160, 3))

def extract_feature(img):
    arr = img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    return extractor.predict(arr, verbose=0).reshape(1, -1)

def predict(img):
    feat = extract_feature(img)
    feat_s = scaler.transform(feat)
    pred = rf.predict(feat_s)[0]
    prob = float(rf.predict_proba(feat_s).max())
    label = le.inverse_transform([pred])[0]
    return label, prob

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict_api():
    file = request.files["image"]
    img = Image.open(file).convert("RGB").resize(IMG_SIZE)
    label, prob = predict(img)
    return jsonify({"label": label, "confidence": prob})

if __name__ == "__main__":
    app.run(debug=True, host='127.0.0.1', port=5000)

