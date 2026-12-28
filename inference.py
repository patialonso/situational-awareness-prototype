
from pathlib import Path
import argparse

import joblib
import numpy as np
import pandas as pd

from train_echo import read_audio, windows, feature_dict


# ==========================================
# ECHO — MODEL CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "echo_random_forest.joblib"
)


# ==========================================
# LOAD TRAINED RANDOM FOREST
# ==========================================

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    artifact = joblib.load(MODEL_PATH)

    return artifact


# ==========================================
# MULTI-LABEL PREDICTION
# ==========================================

def predict_vibration(wav_path):
    """
    Analyse a WAV using the saved Random Forest.

    Returns one or two predicted semantic events.
    """

    artifact = load_model()

    model = artifact["model"]
    labels = artifact["labels"]
    thresholds = np.asarray(
        artifact["thresholds"], dtype=float
    )
    feature_columns = artifact["feature_columns"]

    # Check preprocessing compatibility
    if (
        artifact["sample_rate"] != 8000
        or artifact["window_seconds"] != 1.0
        or artifact["hop_seconds"] != 0.5
        or artifact["feature_version"] != 3
    ):
        raise RuntimeError(
            "Model preprocessing settings do not match "
            "the training feature extractor."
        )

    wav_path = Path(wav_path)

    if not wav_path.is_file():
        raise FileNotFoundError(wav_path)

    # 1. Load and resample audio to 8000 Hz
    signal = read_audio(wav_path)

    # 2. Create 1-second windows with 50% overlap
    signal_windows = windows(signal)

    if not signal_windows:
        raise ValueError(
            "Recording must contain at least 1 second "
            "of audio."
        )

    # 3. Extract identical training features
    features = pd.DataFrame(
        [feature_dict(w) for w in signal_windows]
    )

    features = features[feature_columns]

    # 4. Predict probabilities for each window
    raw_probabilities = model.predict_proba(
        features.to_numpy(dtype=np.float32)
    )

    window_scores = np.zeros(
        (len(signal_windows), len(labels))
    )

    for i, class_probs in enumerate(raw_probabilities):
        positive_class = np.flatnonzero(
            model.classes_[i] == 1
        )

        if len(positive_class):
            window_scores[:, i] = class_probs[
                :, int(positive_class[0])
            ]

    # 5. Average probabilities across windows
    scores = window_scores.mean(axis=0)

    # 6. Apply saved validation thresholds
    selected = np.flatnonzero(scores >= thresholds)

    # Always return at least one event
    if len(selected) == 0:
        selected = np.array([np.argmax(scores)])

    # Return at most two events
    if len(selected) > 2:
        selected = selected[
            np.argsort(scores[selected])[-2:]
        ]

    selected = sorted(
        selected,
        key=lambda i: scores[i],
        reverse=True
    )

    predictions = [labels[i] for i in selected]

    return {
        "file": wav_path.name,
        "predictions": predictions,
        "scores": {
            label: float(score)
            for label, score in zip(labels, scores)
        },
        "windows_analyzed": len(signal_windows)
    }


# ==========================================
# RUN FROM TERMINAL
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="ECHO Random Forest inference"
    )

    parser.add_argument(
        "--wav",
        required=True,
        help="Path to WAV recording"
    )

    args = parser.parse_args()

    result = predict_vibration(args.wav)

    print("\n================================")
    print("ECHO — RANDOM FOREST ANALYSIS")
    print("================================")

    print(f"\nRecording: {result['file']}")
    print(f"Windows analysed: {result['windows_analyzed']}")

    print("\nClass scores:")

    for label, score in result["scores"].items():
        print(f"  {label:18s}: {score:.3f}")

    print("\nSEMANTIC INTERPRETATION:")

    for label in result["predictions"]:
        print(f"  → {label.replace('_', ' ').title()}")
