from pathlib import Path

import joblib
import numpy as np

from classifier.model import get_model
from extractor.feature_extractor import extract_features


AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".mpeg"}
REAL_DIR = Path("data/real")
FAKE_DIR = Path("data/fake")
MODEL_PATH = Path("models/model.pkl")


def list_audio_files(directory):
    if not directory.exists():
        return []
    return [p for p in directory.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS]


def build_dataset():
    features = []
    labels = []

    for path in list_audio_files(REAL_DIR):
        try:
            features.append(extract_features(str(path)))
            labels.append(0)
        except Exception as exc:
            print(f"Skipping file '{path}': {exc}")

    for path in list_audio_files(FAKE_DIR):
        try:
            features.append(extract_features(str(path)))
            labels.append(1)
        except Exception as exc:
            print(f"Skipping file '{path}': {exc}")

    if not features:
        raise RuntimeError("No valid audio files found in data/real or data/fake.")

    return np.vstack(features), np.array(labels, dtype=np.int64)


def main():
    X, y = build_dataset()

    model = get_model()
    model.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Training complete. Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Training failed: {exc}")
        raise SystemExit(1)

