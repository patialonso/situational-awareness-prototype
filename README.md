# ECHO — Environmental Awareness Prototype

**Multimodal Interaction Design · Group 9 · University of Amsterdam · 2026**

A tactile-first environmental awareness instrument for a speculative visually impaired astronaut working with robots inside lava tubes on a fictional planet. The prototype investigates how raw vibration and machine-generated interpretation can complement each other while keeping the wearer in control.

![Original ECHO scenario postcard](docs/echo-postcard.png)

## What the prototype does

**FEEL → ANALYZE → INTERPRET**

1. A facilitator selects one or two environmental events from a recording library.
2. The corresponding signal is played through a Bluetooth amplifier and surface exciter.
3. After playback, a multi-label Random Forest analyses that same signal.
4. A Flask HUD displays up to two semantic labels, followed by spoken feedback.

The five classes are human movement, impact, machine activity, machine fault and ground movement. The interface uses actual waveform data and explicit READY → VIBRATION → ANALYZING → RESULT states. The facilitator controls are a demonstration mechanism, not the intended astronaut-facing interaction. The prototype uses prerecorded signals, not live sensing.

## Technical implementation

- Python / Flask backend; HTML, CSS and JavaScript frontend.
- WAV preprocessing, 8 kHz analysis, one-second windows with 0.5-second overlap, 228 engineered time, frequency and MFCC features.
- Multi-label Random Forest: 650 trees, class-specific thresholds chosen on the validation set, maximum of two predicted labels.
- Physical playback through a Wuzhi Audio Bluetooth amplifier and surface exciter; macOS `say` for semantic speech. A MacBook speaker fallback is available for software testing, not as a substitute for tactile validation.

### Final saved evaluation

These are the values in `models/echo_training_report.json` included in the original digital prototype, rather than results from earlier model versions.

| Evaluation set | Samples | Exact match | Micro F1 | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Held-out individual WAV clips | 12 | 91.7% | 96.0% | 98.2% |
| Synthetic two-event mixtures | 1,200 | 90.1% | 95.6% | 95.5% |

**Limitations:** the split separates WAV files, but related original source groups occur across splits. The individual test set is small, and synthetic mixtures reuse parent recordings. Terrestrial audio and accelerated seismic recordings are proxies for actual transmitted vibration. These results demonstrate a controlled proof of concept, not real-world or safety-critical reliability. No claim is made that the system was validated with astronauts or intended users in an actual deployment.

## Repository structure

```text
app.py                     Flask server and scenario orchestration
inference.py               Model loading and prediction
train_echo.py              Feature extraction, training and evaluation
audio_router.py            Vibration playback and audio-device selection
echo_controller.py         Semantic messages and macOS speech
requirements.txt           Original dependency pins
manifest.csv               Original recording catalogue
models/                    Final model and evaluation report
templates/                 HUD and technical information pages
static/                    JavaScript and CSS
docs/                      Technical notes, scenario and data provenance
scripts/import_recordings.py   Restore local course recordings
```

## Run locally (macOS)

The supplied model was serialized with scikit-learn **1.9.1**; use the original pinned environment in `requirements.txt`. Dependency installation and audio hardware playback are not verified on other systems. Only load trusted joblib model files.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Restore the recordings locally.** They are not distributed in this repository because the source datasets have different terms, including non-commercial and share-alike conditions. If you have the original course archive, run:

```bash
python scripts/import_recordings.py "/path/to/MMIxD group drive-20261228T104600Z-1-001.zip"
```

You can also pass the original `Digital Prototype.zip`. The script verifies the 58 individual recordings against the final prototype's hashes and restores them into gitignored folders. If you do not have the original recordings, the application code and evaluation report can still be inspected, but the original demonstration cannot be reproduced without supplying the audio library. See [data sources](docs/data-sources.md).

Pair the Wuzhi Audio amplifier with the laptop or use the MacBook speaker fallback, then:

```bash
python audio_router.py --list
python app.py
```

Open **http://127.0.0.1:5000**. Select a single event or a two-event mixture in the facilitator panel and run the test. The app is a local Python server; GitHub Pages alone cannot execute it. The original app uses Flask debug mode on loopback for coursework; do not expose it directly on a public server.

To inspect the technical interface, open `/info`. To retrain with the local recording library, use `python train_echo.py --out models_retrained` (the archived final model remains unchanged).

## Design and research

The original proposal explored raw vibration versus semantic feedback, body placement, wearer control and overlapping events. The final demonstration isolates a tactile-first interaction sequence. The hardware is a playback proof of concept: no live piezo/accelerometer feed or astronaut-rated device was implemented. The research protocols and internal interview records are not published here. The original detailed software and evaluation notes are available in [technical-notes.md](docs/technical-notes.md).

## Team and AI-assisted development

Group 9: Bob Verniers, Ekin Atay, Miral Adil Khalil and Patricia Alonso Muñoz. This is a collaborative academic project, not a solo project. Generative AI was used during development and documentation, including code, debugging and ML exploration, and for presentation assets. The team iteratively tested and modified the prototype. The original technical notes describe AI assistance more fully.

**Publication note:** confirm team consent, course rules and rights for the model and assets before making the repository public. No licence for reuse is granted by this package; third-party recordings retain their source terms.
