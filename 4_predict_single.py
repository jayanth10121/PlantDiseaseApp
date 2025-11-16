import numpy as np
import joblib
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, MobileNetV2
from tensorflow.keras.preprocessing.image import img_to_array
import sys

IMG_SIZE = (160, 160)

# Load models
rf = joblib.load("models/rf_model.joblib")
le = joblib.load("models/label_encoder.joblib")
scaler = joblib.load("models/scaler.joblib")

# Load MobileNetV2 for feature extraction
extractor = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
)

def extract_feature(img_path):
    img = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
    arr = img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    emb = extractor.predict(arr, verbose=0).reshape(1, -1)
    return emb

def predict(img_path):
    feat = extract_feature(img_path)
    feat_s = scaler.transform(feat)
    pred = rf.predict(feat_s)[0]
    prob = float(rf.predict_proba(feat_s).max())
    label = le.inverse_transform([pred])[0]
    return label, prob

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python 4_predict_single.py <image.jpg>")
        sys.exit(1)

    img = sys.argv[1]
    label, prob = predict(img)
    print(f"\nPrediction → {label} ({prob:.2f} confidence)\n")
