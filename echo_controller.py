
from pathlib import Path
import subprocess
import time

from audio_router import play_vibration
from inference import predict_vibration


BASE_DIR = Path(__file__).resolve().parent

# Pause after software playback to allow
# Bluetooth output buffering to settle.
AUDIO_GUARD_SECONDS = 0.5


def semantic_message(predictions):
    """Turn predicted labels into a short spoken sentence."""

    names = {
        "person": "human movement",
        "impact": "impact",
        "machine": "machinery",
        "machine_fault": "machine fault",
        "ground_movement": "ground movement",
    }

    readable = [names[label] for label in predictions]

    if len(readable) == 1:
        return f" {readable[0]} detected."

    return (
        f"Possible {readable[0]} and "
        f"{readable[1]} detected."
    )


def speak(message):
    """Use the Mac's built-in speech synthesizer."""

    subprocess.run(
        ["say", message],
        check=True,
    )


def run_echo(wav_path):
    """Run ECHO's physical-first interaction."""

    wav_path = Path(wav_path)

    print("\nECHO — SCENARIO STARTED")

    # Stage 1: physical vibration
    print("\n[1/3] VIBRATION ACTIVE")
    play_vibration(wav_path)

    # Ensure playback has ended before continuing.
    time.sleep(AUDIO_GUARD_SECONDS)

    # Stage 2: semantic analysis
    print("\n[2/3] ANALYSING")
    result = predict_vibration(wav_path)

    # Stage 3: spoken feedback
    message = semantic_message(result["predictions"])

    print("\n[3/3] INTERPRETATION READY")
    print(message)

    speak(message)

    print("\nECHO — SCENARIO COMPLETE")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True)
    args = parser.parse_args()

    run_echo(args.wav)
