
"""ECHO local Flask application.

Single and two-event tactile-first scenarios.

Run:
    python app.py
"""

from __future__ import annotations

import csv
import random
import tempfile
import threading
import time
import math

from pathlib import Path

import numpy as np
import soundfile as sf

from scipy.signal import resample_poly

from flask import (
    Flask,
    jsonify,
    render_template,
    request
)

from audio_router import play_vibration
from inference import predict_vibration
from echo_controller import semantic_message, speak


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MANIFEST = BASE_DIR / "manifest.csv"

app = Flask(__name__)

RAW_TO_SEMANTIC = {
    "footsteps": "person",
    "knock": "impact",
    "glass": "impact",
    "washing": "machine",
    "vacuum": "machine",
    "normal": "machine",
    "fault": "machine_fault",
    "tremor": "ground_movement",
}

LABELS = set(RAW_TO_SEMANTIC.values())

MIX_SAMPLE_RATE = 44100

# Provisional guard for output buffering.
# This does not prove Bluetooth playback has
# physically completed.
PLAYBACK_BUFFER_SECONDS = 0.5


# ==========================================
# 2. SHARED SYSTEM STATE
# ==========================================

state_lock = threading.Lock()

state = {
    "status": "ready",
    "busy": False,
    "result": None,
    "error": None,
    "signal_id": 0,
    "playback_elapsed": 0.0,
    "duration": 0.0
}

waveform_data = {
    "signal_id": 0,
    "duration": 0.0,
    "min": [],
    "max": []
}

playback_started_at = None


# ==========================================
# 3. RECORDING CATALOG
# ==========================================

def recording_catalog():
    """Read usable original WAV files from manifest."""

    catalog = {
        label: []
        for label in LABELS
    }

    with MANIFEST.open(
        newline="",
        encoding="utf-8-sig"
    ) as handle:

        for row in csv.DictReader(handle):

            raw = (
                row.get("event_class") or ""
            ).strip().lower()

            label = RAW_TO_SEMANTIC.get(raw)

            rel = (
                row.get("file") or ""
            ).strip()

            if not label or not rel:
                continue

            path = (BASE_DIR / rel).resolve()

            if not path.is_relative_to(BASE_DIR):
                continue

            if not path.is_file():
                continue

            if path.suffix.lower() != ".wav":
                continue

            # Exclude existing pre-mixed recordings.
            if "MIX" in path.relative_to(BASE_DIR).parts:
                continue

            catalog[label].append(path)

    return catalog


def choose_recordings(events):
    """Choose one real WAV per selected class."""

    catalog = recording_catalog()
    rng = random.SystemRandom()

    paths = []

    for label in events:

        options = catalog.get(label, [])

        if not options:
            raise ValueError(
                f"No usable original WAV for {label}. "
                "Check manifest.csv."
            )

        paths.append(rng.choice(options))

    return paths


# ==========================================
# 4. AUDIO PREPARATION
# ==========================================

def read_mono_at_rate(
    path,
    target_rate=MIX_SAMPLE_RATE
):
    """Read audio as mono and resample if needed."""

    data, rate = sf.read(
        path,
        dtype="float32",
        always_2d=True
    )

    mono = data.mean(axis=1)

    if (
        len(mono) == 0
        or not np.all(np.isfinite(mono))
    ):
        raise ValueError(
            f"Invalid audio file: {path.name}"
        )

    if int(rate) != target_rate:

        divisor = int(
            np.gcd(int(rate), target_rate)
        )

        mono = resample_poly(
            mono,
            target_rate // divisor,
            int(rate) // divisor
        )

    return np.asarray(
        mono,
        dtype=np.float32
    )


def normalise_rms(x):
    """Normalise overall signal energy."""

    level = float(
        np.sqrt(
            np.mean(
                np.square(
                    x,
                    dtype=np.float64
                )
            )
        )
    )

    if level < 1e-8:
        raise ValueError(
            "Cannot mix an effectively silent WAV."
        )

    return x / level


# ==========================================
# 5. MIXED-EVENT GENERATION
# ==========================================

def create_mixture(
    first,
    second,
    first_percent
):
    """Combine two RMS-normalised recordings."""

    a = normalise_rms(
        read_mono_at_rate(first)
    )

    b = normalise_rms(
        read_mono_at_rate(second)
    )

    rng = random.SystemRandom()

    # Offset up to 250 ms.
    # Use silence instead of circular wrapping.
    offset = rng.randint(
        -int(0.25 * MIX_SAMPLE_RATE),
        int(0.25 * MIX_SAMPLE_RATE)
    )

    a_start = max(0, -offset)
    b_start = max(0, offset)

    total_length = max(
        a_start + len(a),
        b_start + len(b)
    )

    aa = np.zeros(
        total_length,
        dtype=np.float32
    )

    bb = np.zeros(
        total_length,
        dtype=np.float32
    )

    aa[
        a_start:a_start + len(a)
    ] = a

    bb[
        b_start:b_start + len(b)
    ] = b

    weight = first_percent / 100.0

    mixed = (
        weight * aa
        + (1.0 - weight) * bb
    )

    # Avoid clipping while preserving the
    # relative contributions of A and B.
    peak = float(
        np.max(np.abs(mixed))
    )

    if peak < 1e-8:
        raise ValueError(
            "Mixed waveform is silent."
        )

    mixed *= min(
        1.0,
        0.90 / peak
    )

    return mixed.astype(
        np.float32
    )


# ==========================================
# 6. REAL WAVEFORM DATA
# ==========================================

def make_waveform(path, bins=800):
    """Build an amplitude envelope of the exact WAV.

    Each bin contains its minimum and maximum
    amplitude, preserving short impact peaks.
    """

    data, sample_rate = sf.read(
        path,
        dtype="float32",
        always_2d=True
    )

    mono = data.mean(axis=1)

    if (
        not len(mono)
        or not np.all(np.isfinite(mono))
    ):
        raise ValueError(
            "Invalid audio for waveform display."
        )

    step = max(
        1,
        math.ceil(len(mono) / bins)
    )

    minima = []
    maxima = []

    for offset in range(
        0,
        len(mono),
        step
    ):
        chunk = mono[
            offset:offset + step
        ]

        minima.append(
            round(
                float(chunk.min()),
                5
            )
        )

        maxima.append(
            round(
                float(chunk.max()),
                5
            )
        )

    return {
        "duration": len(mono) / sample_rate,
        "min": minima,
        "max": maxima
    }


# ==========================================
# 7. STATE UPDATE
# ==========================================

def update_state(**changes):

    with state_lock:
        state.update(changes)


# ==========================================
# 8. RUN COMPLETE ECHO SCENARIO
# ==========================================

def run_scenario(events, balance):

    global playback_started_at

    temp_file = None

    try:
        paths = choose_recordings(events)

        if len(paths) == 1:

            # Playback and inference use the
            # exact same original recording.
            scenario_path = paths[0]

        else:

            mixed = create_mixture(
                paths[0],
                paths[1],
                balance
            )

            # Save the exact mixed signal.
            with tempfile.NamedTemporaryFile(
                suffix=".wav",
                delete=False
            ) as handle:

                temp_file = Path(
                    handle.name
                )

            sf.write(
                temp_file,
                mixed,
                MIX_SAMPLE_RATE,
                subtype="PCM_16"
            )

            scenario_path = temp_file

        # Prepare waveform from the exact file
        # used for playback and inference.
        envelope = make_waveform(
            scenario_path
        )

        with state_lock:

            waveform_data.update(
                signal_id=state["signal_id"],
                **envelope
            )

            state["duration"] = (
                envelope["duration"]
            )

            playback_started_at = (
                time.monotonic()
            )

        print(
            "ECHO source WAVs:",
            [p.name for p in paths],
            flush=True
        )

        # 1. PLAY RAW VIBRATION
        play_vibration(scenario_path)

        # Provisional hardware buffering guard
        time.sleep(
            PLAYBACK_BUFFER_SECONDS
        )

        # 2. ANALYZE SAME WAVEFORM
        update_state(
            status="analyzing",
            playback_elapsed=envelope["duration"]
        )

        prediction = predict_vibration(
            scenario_path
        )

        # 3. SEMANTIC RESULT
        prediction["message"] = semantic_message(
            prediction["predictions"]
        )

        update_state(
            status="result",
            result=prediction
        )

        # 4. SPOKEN INTERPRETATION
        speak(
            prediction["message"]
        )

    except Exception as exc:

        print(
            "ECHO error:",
            repr(exc),
            flush=True
        )

        update_state(
            status="error",
            error=str(exc)
        )

    finally:

        if temp_file is not None:
            temp_file.unlink(
                missing_ok=True
            )

        update_state(
            busy=False
        )


# ==========================================
# 9. FLASK ROUTES
# ==========================================

@app.get("/")
def home():

    return render_template(
        "index.html"
    )


@app.post("/api/start")
def start():

    payload = (
        request.get_json(silent=True)
        or {}
    )

    mode = payload.get("mode")
    events = payload.get("events")

    if (
        mode not in ("single", "mixed")
        or not isinstance(events, list)
    ):
        return jsonify(
            error=(
                "Choose a valid single or "
                "mixed scenario."
            )
        ), 400

    expected_count = (
        1 if mode == "single" else 2
    )

    if (
        len(events) != expected_count
        or any(
            x not in LABELS
            for x in events
        )
    ):
        return jsonify(
            error=(
                "Select one or two valid "
                "event classes."
            )
        ), 400

    if len(set(events)) != len(events):
        return jsonify(
            error=(
                "Choose two different events."
            )
        ), 400

    balance = payload.get(
        "balance",
        50
    )

    if mode == "mixed":

        if (
            type(balance) not in (int, float)
            or not 10 <= balance <= 90
        ):
            return jsonify(
                error=(
                    "Balance must be "
                    "between 10 and 90."
                )
            ), 400

    with state_lock:

        if state["busy"]:
            return jsonify(
                error=(
                    "A scenario is already running."
                )
            ), 409

        state.update(
            status="vibration",
            busy=True,
            result=None,
            error=None,
            duration=0.0,
            playback_elapsed=0.0,
            signal_id=state["signal_id"] + 1
        )

        waveform_data.update(
            signal_id=state["signal_id"],
            duration=0.0,
            min=[],
            max=[]
        )

        global playback_started_at
        playback_started_at = None

    threading.Thread(
        target=run_scenario,
        args=(events, balance),
        daemon=True
    ).start()

    return jsonify(
        status="vibration"
    )


@app.get("/api/status")
def status():

    with state_lock:

        snapshot = state.copy()

        if (
            snapshot["status"] == "vibration"
            and playback_started_at is not None
        ):
            snapshot["playback_elapsed"] = min(
                snapshot["duration"],
                max(
                    0.0,
                    time.monotonic()
                    - playback_started_at
                )
            )

        return jsonify(snapshot)


@app.get("/api/waveform")
def waveform():

    with state_lock:
        return jsonify(
            waveform_data.copy()
        )

@app.get("/info")
def info():
    return render_template("info.html")


# ==========================================
# 10. START SERVER
# ==========================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False,
        threaded=True
    )
