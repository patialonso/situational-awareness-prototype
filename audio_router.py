
from pathlib import Path
import argparse

import numpy as np
import soundfile as sf
import sounddevice as sd


# ==========================================
# ECHO — AUDIO CONFIGURATION
# ==========================================

VIBRATION_DEVICE = "Wuzhi Audio"
SPEECH_DEVICE = "MacBook Air Speakers"

# Low volume for initial testing (10%)
TEST_VOLUME = 0.10


# ==========================================
# FIND AUDIO OUTPUT DEVICE
# ==========================================

def find_output_device(name):
    """Find an available audio output by name."""

    for index, device in enumerate(sd.query_devices()):
        if (
            name.lower() in device["name"].lower()
            and device["max_output_channels"] > 0
        ):
            return index

    return None


# ==========================================
# LIST AUDIO DEVICES
# ==========================================

def show_devices():
    """Print all available audio output devices."""

    print("\nECHO — AVAILABLE AUDIO OUTPUTS\n")

    for index, device in enumerate(sd.query_devices()):
        if device["max_output_channels"] > 0:
            print(f"{index}: {device['name']}")


# ==========================================
# SELECT VIBRATION OUTPUT
# ==========================================

def select_vibration_device():
    """Prefer Wuzhi Audio, otherwise use MacBook speakers."""

    device = find_output_device(VIBRATION_DEVICE)

    if device is not None:
        print("\nWuzhi Audio connected.")
        print("Using surface exciter.")
        return device

    print("\nWuzhi Audio not connected.")
    print("Using MacBook speakers for testing.")

    device = find_output_device(SPEECH_DEVICE)

    if device is None:
        raise RuntimeError(
            "Neither Wuzhi Audio nor MacBook speakers are available."
        )

    return device


# ==========================================
# PLAY VIBRATION
# ==========================================

def play_vibration(wav_path):
    """
    Play a WAV through the selected vibration output.
    Wait until playback has finished before returning.
    """

    device = select_vibration_device()

    wav_path = Path(wav_path)

    if not wav_path.is_file():
        raise FileNotFoundError(
            f"Audio file not found: {wav_path}"
        )

    # Read original WAV file
    signal, sample_rate = sf.read(
        wav_path,
        dtype="float32"
    )

    # Convert stereo audio to mono if necessary
    if signal.ndim == 2:
        signal = np.mean(signal, axis=1)

    # Duplicate mono signal across stereo outputs
    # Compatible with the amplifier's left/right channels
    output_channels = sd.query_devices(device)["max_output_channels"]

    if output_channels >= 2:
        signal = np.column_stack((signal, signal))
        channels = 2
    else:
        channels = 1

    # Lower volume for testing
    signal = signal * TEST_VOLUME

    # Confirm selected device supports this signal
    sd.check_output_settings(
        device=device,
        channels=channels,
        samplerate=sample_rate,
        dtype="float32"
    )

    duration = len(signal) / sample_rate
    device_name = sd.query_devices(device)["name"]

    print("\n================================")
    print("ECHO — VIBRATION PLAYBACK")
    print("================================")
    print(f"Output: {device_name}")
    print(f"File: {wav_path.name}")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Duration: {duration:.2f} seconds")

    print("\nPlaying vibration...")

    # Playback to explicitly selected device
    sd.play(
        signal,
        samplerate=sample_rate,
        device=device
    )

    # Wait until software playback completes
    sd.wait()

    print("\nVibration playback finished.")


# ==========================================
# RUN FROM TERMINAL
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="ECHO vibration playback"
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="Show available audio devices"
    )

    parser.add_argument(
        "--wav",
        type=str,
        help="Path to WAV recording"
    )

    args = parser.parse_args()

    if args.list:
        show_devices()

    elif args.wav:
        play_vibration(args.wav)

    else:
        show_devices()
        print("\nUse --wav to play a recording.")
