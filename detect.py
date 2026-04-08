import argparse
from pathlib import Path

import joblib

from extractor.feature_extractor import extract_features


MODEL_PATH = Path("models/model.pkl")


def main():
    parser = argparse.ArgumentParser(description="Detect whether an audio file is real or fake.")
    parser.add_argument("file_path", help="Path to the audio file")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        print(f"Model not found at {MODEL_PATH}. Train the model first.")
        raise SystemExit(1)

    try:
        model = joblib.load(MODEL_PATH)
    except Exception as exc:
        print(f"Could not load model: {exc}")
        raise SystemExit(1)

    try:
        features = extract_features(args.file_path)
    except Exception as exc:
        print(f"Feature extraction failed: {exc}")
        raise SystemExit(1)

    probabilities = model.predict_proba(features.reshape(1, -1))[0]
    class_probs = {int(cls): float(prob) for cls, prob in zip(model.classes_, probabilities)}
    real_prob = class_probs.get(0, 0.0)
    fake_prob = class_probs.get(1, 0.0)

    if fake_prob > real_prob:
        label = "FAKE"
        confidence = fake_prob
    else:
        label = "REAL"
        confidence = real_prob

    print(f"Prediction: {label}")
    print(f"Confidence: {confidence * 100:.2f}%")


if __name__ == "__main__":
    main()

