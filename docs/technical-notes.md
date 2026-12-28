# ECHO — Environmental Awareness Prototype

## Overview

The project explores whether environmental vibration can become an additional source of information in situations where sight alone may not be enough to understand what is happening nearby.

The main interaction principle is:

**FEEL → ANALYZE → INTERPRET**

 First we experience the raw vibration physically through a surface exciter. Only after the vibration has finished does the system analyse the same signal using a trained machine-learning model. The result is then presented as a short semantic interpretation through the visual interface and spoken feedback.

The software interaction follows:

**READY → VIBRATION → ANALYZING → RESULT**

The order is intentional. For presentation purposes however since vibrations can last for a long time. The plan is that as soon as it analyses the signal it will give you the interpretation

---

## What this prototype demonstrates

The prototype demonstrates a complete tactile-first interaction pipeline:

1. Select or construct an environmental event for testing.
2. Reproduce the corresponding WAV signal physically through a surface exciter.
3. Wait until vibration playback finishes.
4. Analyse the same signal using a trained multi-label Random Forest.
5. Apply class-specific decision thresholds.
6. Return up to two predicted environmental event categories.
7. Display the interpretation in the astronaut-facing HUD.
8. Speak the semantic interpretation through the laptop speakers.

For demonstration purposes, a facilitator panel allows the researchers to select known test scenarios.

This panel is not part of the imagined astronaut interaction. In the intended scenario, the astronaut would encounter vibrations naturally in the environment rather than manually selecting an event.

---

## Interaction modalities

The prototype combines two modalities:

### Haptic

The original WAV signal is reproduced as physical vibration through a surface exciter.

### Audio

After analysis is complete, the interpretation is spoken through the MacBook speakers.

Raw vibration playback and spoken interpretation are intentionally separated so that they do not occur at the same time.

---

## Environmental event categories

The final classifier uses five semantic categories:

- **Human movement**
- **Impact**
- **Machine activity**
- **Machine fault**
- **Ground movement**

Several raw recording categories are mapped into these broader semantic classes.

For example:

| Raw recording type | Semantic category |
|---|---|
| Footsteps | Human movement |
| Knock | Impact |
| Glass breaking | Impact |
| Washing machine | Machine activity |
| Vacuum cleaner | Machine activity |
| Normal machinery | Machine activity |
| Faulty machinery | Machine fault |
| Tremor | Ground movement |

The system is multi-label, meaning that it can return up to **two categories from the same signal**.

This allows the prototype to simulate situations where two events occur simultaneously.

---

# Project Structure

The project folder contains the following main files and directories:

```text
ECHO vibration library/
│
├── app.py
├── inference.py
├── train_echo.py
├── audio_router.py
├── echo_controller.py
├── manifest.csv
│
├── models/
│   ├── echo_random_forest.joblib
│   └── echo_training_report.json
│
├── templates/
│   ├── index.html
│   └── info.html
│
├── static/
│   ├── echo_app.js
│   └── style.css
│
├── FAM/
├── DOM/
├── TOY/
└── MIX/ (optional historical clips, not required)
```

In this repository, the recording folders are restored locally using `scripts/import_recordings.py` (see the main README). The obsolete root-level model is not included.

The generated `__pycache__`, `.DS_Store` and `__MACOSX` files are operating-system artefacts and are not required to run the prototype.

---

# Main software files

## `app.py`

This is the main Flask application.

It coordinates the full interaction:

- reads the recording catalogue
- selects test recordings
- creates two-event mixtures when required
- prepares waveform data for the interface
- starts vibration playback
- waits for playback to finish
- starts machine-learning inference
- sends the final prediction to the interface
- triggers semantic speech output

It also controls the shared states used by the web interface:

```text
READY
VIBRATION
ANALYZING
RESULT
```

The Flask server is started from this file.

---

## `inference.py`

This file performs prediction using the final trained model.

It loads:

```text
models/echo_random_forest.joblib
```

For each new WAV signal, it:

1. loads the audio
2. resamples it to 8 kHz
3. divides it into 1-second analysis windows
4. uses a 0.5-second step between windows
5. extracts the same features used during training
6. obtains Random Forest scores for each semantic category
7. applies the saved class thresholds
8. returns a maximum of two labels

This ensures that prediction uses the same preprocessing and feature representation as training.

---

## `train_echo.py`

This file contains the full machine-learning training pipeline.

It performs:

- manifest loading
- label mapping
- file validation
- train / validation / test splitting
- signal preprocessing
- window generation
- feature extraction
- synthetic two-event mixture generation
- Random Forest model selection
- validation-based threshold optimisation
- final evaluation
- model saving

Running this file retrains the machine-learning model.

Retraining is not necessary for demonstrating the submitted prototype because the final trained model is already included in `models/`.

---

## `audio_router.py`

This file manages physical vibration playback.

The intended vibration output device is:

```text
Wuzhi Audio
```

This is the Bluetooth amplifier connected to the surface exciter.

The script searches for the device by name rather than relying on a fixed device number because macOS audio-device indexes may change between sessions.

If `Wuzhi Audio` is unavailable, the current prototype can fall back to the MacBook speakers for software testing.

The fallback is only for development and demonstration troubleshooting. It does not reproduce the intended tactile interaction.

---

## `echo_controller.py`

This file converts model labels into short semantic messages and manages spoken feedback.

Its role is to translate technical class names into interpretations that can be presented to the user.

For example, a model prediction such as:

```text
machine_fault
```

can be turned into a short user-facing interpretation.

Speech occurs after raw vibration playback and machine analysis.

---

# Interface files

## `templates/index.html`

This is the main astronaut-facing Environmental Awareness System interface.

It contains:

- system state
- waveform visualization
- prediction result
- facilitator test controls
- navigation to the technical information page

The facilitator controls exist to make the prototype repeatable during testing and presentation.

---

## `templates/info.html`

This is the supporting technical documentation interface.

It explains:

- model performance
- evaluation metrics
- Random Forest configuration
- thresholds
- interaction order
- signal features
- semantic categories
- training procedure
- limitations

It is intended to make the technical reasoning behind the prototype visible without requiring that all of it be explained during the live demonstration.

---

## `static/echo_app.js`

This JavaScript file controls the browser-side interaction.

It manages:

- facilitator controls
- application state changes
- waveform visualization
- communication with the Flask backend
- result display
- interface updates during playback and analysis

The waveform is based on the actual WAV signal being used in the current test rather than a decorative animation.

---

## `static/style.css`

Contains the visual design of the astronaut HUD and technical information page.

The interface uses a dark scientific-instrument aesthetic with high contrast, restrained visual effects and clear system-state feedback.

---

# Dataset

The prototype uses WAV recordings stored in four folders.

## `FAM/`

Contains familiar terrestrial sound-event recordings including:

- footsteps
- knocks
- glass impacts
- washing machines
- vacuum cleaners

These recordings primarily originate from the ESC-50 environmental sound dataset.

---

## `DOM/`

Contains machine-operation and tremor recordings.

This includes:

- normal machinery
- machine faults
- tremor-like signals

The machinery recordings include related normal and abnormal machine examples.

The tremor recordings represent ground-movement proxies.

---

## `TOY/`

Contains an additional machine-fault recording used to increase source diversity within that category.

---

## `MIX/`

Contains earlier pre-generated two-event mixtures.

These files are preserved as part of the project history but are **excluded from the final training pipeline** because their parent recordings may also appear elsewhere in the dataset and could cause data leakage.

The final training process instead creates controlled synthetic mixtures after the data have been divided into training, validation and test sets.

---

# `manifest.csv`

`manifest.csv` is the recording catalogue.

For each WAV it records information such as:

- file path
- event class
- source library
- original source filename
- duration
- sample rate
- number of channels
- normalization information
- notes

Ground-truth labels are taken from the manifest rather than inferred only from filenames.

The manifest also preserves information about where the recordings came from, which is important for understanding the limitations of the evaluation.

---

# Machine-learning model

The final model is a **multi-label Random Forest classifier**.

The model was selected because the prototype uses a relatively small dataset together with engineered signal features.

This makes a Random Forest suitable for the prototype because it:

- works well with structured numerical features
- does not require thousands of training recordings
- can run locally on a laptop
- allows prediction scores to be obtained for multiple classes
- is easier to inspect and justify than a large neural network for this dataset size

The final model configuration is:

```text
Model: Random Forest

Number of trees: 650
Minimum samples per leaf: 2
Maximum features: sqrt
Maximum tree depth: unrestricted

Semantic classes: 5
Maximum returned labels: 2

Analysis sample rate: 8 kHz
Analysis window: 1.0 second
Window step: 0.5 seconds

Extracted features: 228
```

---

# Signal features

The Random Forest does not directly analyse concepts such as “a person walking” or “a machine breaking.”

Instead, each audio window is converted into numerical signal characteristics.

The feature set includes measurements related to:

- time-domain energy
- signal variation
- peaks and impulsiveness
- frequency-band energy
- spectral structure
- dominant frequency
- spectral entropy
- spectral contrast
- Mel-frequency information
- 20 MFCC coefficients
- MFCC changes over time
- Mel-spectrum statistics

Together these produce **228 numerical features** for the classifier.

---

# Multi-label prediction

The model produces a score for each of the five semantic categories.

A score by itself is not yet a final prediction.

For example:

```text
Machine activity: 0.62
Machine fault:    0.18
Impact:           0.11
Human movement:   0.09
Ground movement:  0.04
```

Each class has a decision threshold.

Only categories that exceed their threshold can be included in the final interpretation.

The system then returns a maximum of two labels.

---

# Decision thresholds

The final thresholds are:

| Event category | Threshold |
|---|---:|
| Machine activity | **0.40** |
| Machine fault | **0.25** |
| Ground movement | **0.50** |
| Impact | **0.50** |
| Human movement | **0.50** |

The thresholds were selected using the **validation set**, not the final test data.

Different threshold combinations were evaluated using the following validation objective:

```text
0.60 × Exact Match
+ 0.25 × Micro F1
+ 0.15 × Macro F1
```

Exact Match received the highest weight because correctly identifying the complete set of events was the main objective.

Micro F1 was included to measure individual event detections across the dataset.

Macro F1 was included to prevent strong performance on common classes from completely hiding weaker performance on other categories.

Only classes with enough positive validation support were tuned.

For under-supported classes, the default threshold of:

```text
0.50
```

was retained to reduce the risk of overfitting to a very small validation sample.

The final tuned values were therefore:

```text
Machine activity = 0.40
Machine fault = 0.25
```

while the other three categories remained at `0.50`.

The selected validation configuration achieved a composite validation score of approximately:

```text
0.8515
```

After the model configuration and thresholds were selected, those choices were frozen before final test evaluation.

---

# Training and evaluation procedure

The model development process follows three stages:

```text
TRAIN → VALIDATION → TEST
```

## Training set

Used to train the Random Forest.

Synthetic mixtures are also generated from training recordings to teach the system about overlapping events.

---

## Validation set

Used to:

- compare Random Forest configurations
- select the final model configuration
- select decision thresholds

The final test results are not used to make these decisions.

---

## Test set

Used only after model configuration and thresholds have been selected.

Two different evaluations are reported:

1. real single-event WAV recordings
2. synthetic two-event mixtures

This distinction is important because synthetic mixtures are not equivalent to independent physical recordings of two real events occurring simultaneously.

---

# Final model performance (info about the prototype)

## Single-event test

The final model was evaluated on:

```text
12 held-out WAV recordings
```

Results:

| Metric | Result |
|---|---:|
| Exact Match | **91.7%** |
| Micro F1 | **96.0%** |
| Macro F1 | **98.2%** |

Exact Match means that the complete predicted set of event labels had to be correct.

---

## Synthetic two-event test

The final model was also evaluated on:

```text
1,200 synthetic two-event mixtures
```

Results:

| Metric | Result |
|---|---:|
| Exact Match | **90.1%** |
| Micro F1 | **95.6%** |
| Macro F1 | **95.5%** |

These results show that the classifier can recognise the controlled event combinations used in this prototype.

They should not be interpreted as evidence of field-ready performance.

---

# Important evaluation limitations

This project is a proof of concept.

The reported results have several important limitations.

## Earth recordings are used as proxies

A representative dataset of vibration events measured inside extraterrestrial lava tubes was not available.

The prototype therefore uses terrestrial audio recordings as stand-ins for possible environmental vibration categories.

Audio recordings are not automatically equivalent to contact vibration measurements travelling through rock, an astronaut suit or an extraterrestrial cave environment.

---

## Limited independent examples

Some classes contain very few independent source groups.

The single-event test contains only 12 WAV files.

High performance for these classes should therefore be interpreted cautiously.

---

## Synthetic mixtures are not independent real-world events

The 1,200 two-event test examples are generated by combining held-out recordings.

They are useful for evaluating controlled multi-label behaviour.

However, they reuse a limited pool of parent recordings and should not be described as 1,200 independent physical observations.

Two signals mixed digitally are also not equivalent to two vibrations travelling through a real geological environment.

---

## Model scores are not calibrated probabilities

A Random Forest score of:

```text
0.90
```

does not mean there is a verified 90% probability that an event is occurring.

The scores are used as decision values together with the saved thresholds.

---

# Saved model files

## `models/echo_random_forest.joblib`

This is the **final model artifact used by `inference.py` and the Flask application**.

It stores:

- trained Random Forest
- semantic labels
- class thresholds
- feature-column definitions
- preprocessing settings
- maximum-label behaviour
- refit configuration

This is the model file required to run the submitted prototype.

---

## `models/echo_training_report.json`

This stores the final training and evaluation record, including:

- data split information
- source-overlap limitations
- model candidates
- winning configuration
- threshold values
- validation score
- final test metrics
- class-specific metrics
- evaluation interpretation

This file can be inspected without retraining the model.

---

## `echo_random_forest_5class.joblib`

A second model artifact is present at the project root from an earlier stage of development.

The final application does **not** use this file.

The submitted application loads:

```text
models/echo_random_forest.joblib
```

The root-level file is retained only as part of the development history and should not be used for final inference.

---

# Hardware setup

The physical prototype consists of:

- MacBook
- Bluetooth amplifier board
- surface exciter / resonance speaker
- power supply / battery
- connecting wires
- mounting strap 

---

# Audio routing

The prototype separates tactile vibration playback from semantic speech.

## Raw vibration

Preferred output:

```text
Wuzhi Audio
```

This corresponds to the Bluetooth amplifier connected to the surface exciter.

---

## Semantic speech

The spoken result is intended to use:

```text
MacBook Air Speakers
```

This keeps the interpretation separate from the tactile signal.

The system is designed so that semantic speech occurs only after vibration playback has finished.

---

# Running the prototype

## 1. Open the project folder

In Terminal:

```bash
cd "ECHO vibration library"
```

---

## 2. Install dependencies

The project requires Python 3 and the following main packages:

```text
Flask
numpy
pandas
scipy
librosa
soundfile
sounddevice
scikit-learn
joblib
```

Recommended installation:

```bash
python3 -m pip install Flask numpy pandas scipy librosa soundfile sounddevice scikit-learn joblib
```

For the archived trained model, use the included pinned requirements instead of unpinned package installation:

```bash
python3 -m pip install -r requirements.txt
```

---

## 3. Check the audio device

To list available audio outputs:

```bash
python3 audio_router.py --list
```

If the physical setup is connected, the Bluetooth amplifier should appear under a device name matching:

```text
Wuzhi Audio
```

If it is not present, the prototype can still be tested through the MacBook speakers.

---

## 4. Start the Flask application

Run:

```bash
python3 app.py
```

Then open the address shown by Flask, normally:

```text
http://127.0.0.1:5000
```

---

# Demonstration procedure

A typical demonstration is:

1. Connect the Bluetooth amplifier and surface exciter.
2. Confirm that `Wuzhi Audio` is visible as an output device.
3. Start `app.py`.
4. Open the local Flask interface.
5. Use the facilitator panel to select either:
   - a single event, or
   - two simultaneous events.
6. Press **Run Test**.
7. The user first feels the raw vibration.
8. The interface changes to **ANALYZING** only after playback completes.
9. The Random Forest analyses the same signal.
10. The HUD displays the prediction.
11. The result is spoken through the laptop.
12. Compare the expected scenario with the model prediction in the facilitator panel.

The facilitator panel should not be interpreted as part of the astronaut-facing experience. It exists to make testing repeatable.

---

# Retraining the model

The included model is already trained.

Retraining is only necessary if the dataset or machine-learning configuration is changed.

To retrain:

```bash
python3 train_echo.py
```

This may replace or regenerate:

```text
models/echo_random_forest.joblib
models/echo_training_report.json
```

The final submitted model should therefore be preserved before experimenting with retraining.

---

# Reproducibility notes

To reproduce the submitted prototype behaviour as closely as possible:

- keep the included WAV files unchanged
- keep `manifest.csv` unchanged
- use the included final model artifact
- use the saved decision thresholds
- do not tune thresholds using the test results
- keep the same playback order
- keep vibration and semantic speech separate
- use the same physical exciter placement during comparisons where possible
- keep amplifier volume and laptop output level consistent during tactile tests

The exact tactile sensation also depends on:

- mounting position
- contact pressure
- exciter surface
- amplifier gain
- Bluetooth behaviour
- participant perception

For this reason, software reproduction does not guarantee identical physical sensation.

---

# Use of generative AI

Generative AI was used extensively during development of this prototype.

ChatGPT was used for support with:

- interaction ideation
- prototype architecture
- Python development
- Flask integration
- debugging
- Random Forest development
- feature extraction
- validation logic
- threshold optimisation
- frontend HTML
- CSS
- JavaScript
- waveform implementation
- documentation
- interpretation of model results

The development process was iterative.

Prompts, generated code, errors, model outputs and design decisions were discussed with AI and then tested and modified in the working prototype.

The private development-chat link is omitted from this public-facing package.
