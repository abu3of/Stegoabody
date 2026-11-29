# Stegoabody

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Platform](https://img.shields.io/badge/platform-Linux-lightgrey)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)

A small Linux command-line tool that uses a convolutional neural network to classify an image as **Clean** or **Stego** (containing hidden data).

```
stegoabody analyze image.png
```

## Table of contents

- [Overview](#overview)
- [How the model works](#how-the-model-works)
- [Original evaluation results](#original-evaluation-results)
- [Installation](#installation)
- [Usage](#usage)
- [Limitations](#limitations)
- [Project structure](#project-structure)
- [Testing](#testing)
- [License](#license)

## Overview

This repository is a command-line port of an existing Windows GUI application. The trained **V5 model** (`Steganalysis_V5_Model.h5`), its preprocessing and its decision rule are unchanged; only the interface is new.

The tool does exactly one thing: it analyzes **one image per command** and prints the model's binary prediction and confidence. It does not identify the embedding technique, locate or extract a payload, or perform other forensic analysis.

## How the model works

### Preprocessing

Identical to the original GUI and to the training/evaluation notebook:

1. Open the image and convert it to **RGB**.
2. If it is not 512×512, resize to **512×512** (nearest-neighbour, the Keras default).
3. Convert to `float32` and divide by **255**.
4. Add a batch dimension: input shape `(1, 512, 512, 3)`.

### Architecture

Read from the model file's embedded Keras configuration (Keras 3.10.0, Functional model):

| # | Layer | Details | Output shape |
|---|-------|---------|--------------|
| 1 | Input | RGB image | 512×512×3 |
| 2 | DepthwiseConv2D | 3×3, depth multiplier 3, `same`, no bias, initialized with three fixed high-pass kernels and left trainable | 512×512×9 |
| 3 | BatchNormalization | | 512×512×9 |
| 4 | Conv2D + MaxPool 2×2 | 32 filters, 3×3, ReLU, `same` | 256×256×32 |
| 5 | Conv2D, BatchNorm, MaxPool 2×2 | 64 filters, 3×3, ReLU | 128×128×64 |
| 6 | Conv2D, BatchNorm, MaxPool 2×2 | 128 filters, 3×3, ReLU | 64×64×128 |
| 7 | GlobalAveragePooling2D | | 128 |
| 8 | Dense + Dropout | 256 units, ReLU; dropout 0.5 | 256 |
| 9 | Dense | 1 unit, **sigmoid** | 1 |

Total: 129,142 parameters (computed from the layer configuration).

The first layer is a small "SRM-inspired" noise-residual front end: it emphasizes pixel-level differences rather than image content. It uses three simple kernels, not the full 30-filter SRM bank.

### Output and decision rule

The network outputs a single sigmoid value `p`. Labels follow the training folder order: **0 = Clean, 1 = Stego**.

- `p > 0.5` → **Stego**, confidence = `p × 100`
- otherwise → **Clean**, confidence = `(1 − p) × 100`

The "confidence" is the network's raw sigmoid output, **not** a calibrated probability.

## Original evaluation results

> **Original reported test accuracy: 99.96%**

This figure comes from the author's original evaluation of the V5 model in the training notebook: 20,000 test images at 512×512, threshold 0.5.

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| Clean | 0.9955 | 1.0000 | 0.9978 | 2,000 |
| Stego | 1.0000 | 0.9995 | 0.9997 | 18,000 |
| **Accuracy** | | | **0.9996** | 20,000 |

Please read these numbers with the following context:

- They are the **originally reported** results from the author's own test split. They were **not re-measured** while preparing this repository, and the dataset is not included here.
- The test set is imbalanced (90% Stego, 10% Clean), so overall accuracy is dominated by the Stego class.
- The notebook does not state which steganography methods the dataset contains. Performance on images from other sources, on other embedding methods, or after re-compression or resizing is **unknown**.
- **Provenance note:** in the saved notebook, the V5 training cell shows an interrupted run. The shipped `.h5` was trained in a separate session, so the notebook alone does not reproduce the model.

## Installation

Targets Linux (Kali, Ubuntu, Debian), Python 3.10+ and roughly 1 GB of disk space, mostly for TensorFlow. The bundled model is about 1.6 MB.

### Recommended: pipx

Recent Kali, Debian and Ubuntu releases block `pip install` into the system Python (PEP 668), so use `pipx`:

```bash
sudo apt update
sudo apt install -y pipx python3-venv
pipx ensurepath          # then open a new terminal

git clone https://github.com/USERNAME/Stegoabody.git
cd Stegoabody
pipx install .

stegoabody --help
```

### Alternative: virtual environment

```bash
git clone https://github.com/USERNAME/Stegoabody.git
cd Stegoabody
python3 -m venv .venv
source .venv/bin/activate
pip install .
stegoabody --help
```

### CPU and GPU

The tool runs on CPU, which is sufficient for single-image analysis. To save disk space on a machine without a GPU you can use `tensorflow-cpu`: install it first, then install the project. GPU acceleration is not required and is not covered here.

### Troubleshooting

- **`error: externally-managed-environment`**: use pipx or a virtual environment (above).
- **No matching distribution for `tensorflow`**: TensorFlow publishes wheels only for certain Python versions. Check which one your system has with `python3 --version`, then install with a supported interpreter, for example `pipx install --python python3.12 .`.
- **`Could not load model`**: make sure `keras>=3.10` is installed; the model was saved with Keras 3.10.0.
- **Slow first run**: TensorFlow takes a few seconds to import and load the model.

## Usage

```bash
stegoabody --help
stegoabody --version
stegoabody analyze image.png
```

Supported formats: **PNG, JPEG, BMP** (detected from file content, not the file extension).

Options for `analyze`:

| Option | Description |
|--------|-------------|
| `--model PATH` | Use a different model file instead of the bundled V5 model |
| `--no-color` | Disable colored output (also honored: the `NO_COLOR` environment variable) |

### Example output

The layout below is illustrative; the values are placeholders, not a real result.

```
$ stegoabody analyze image.png
File        : image.png
Image       : 512x512 PNG, 245,760 bytes
Prediction  : STEGO
Confidence  : 97.31%  (raw model score: 0.973100)
Note        : machine-learning prediction, not proof. The score is the network's raw
              sigmoid output, not a calibrated probability.
```

Diagnostics and warnings go to stderr, results to stdout.

### Exit codes

| Code | Meaning |
|------|---------|
| 0 | Analysis completed (either label) |
| 1 | Invalid, missing or unsupported image, or a model error |
| 2 | Command-line usage error |

### Image size

The model was trained on 512×512 images. Images of other sizes are still analyzed, after being resized exactly as the original GUI did, and a warning is printed. Resizing alters the pixel-level noise the model relies on, so treat such results with extra caution.

## Limitations

- A prediction is **not proof**. A "Clean" result does not guarantee an image contains no hidden data, and a "Stego" result is not confirmation of it.
- The tool reports a binary label only.
- Reliability on data unlike the training set is unknown (see [evaluation notes](#original-evaluation-results)).

## Project structure

```
Stegoabody/
├── src/stegoabody/
│   ├── cli.py            # argument parsing and terminal output
│   ├── preprocessing.py  # image validation + original preprocessing
│   ├── model.py          # model loading, inference, decision rule
│   └── models/
│       └── Steganalysis_V5_Model.h5   # original trained model (unchanged)
├── tests/
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

Model file integrity (SHA-256 of the original, unmodified model):

```
f6d7e246e9d56098327e55bb5b0f8abe9107298b6763189722913608e17428e5
```

## Testing

```bash
pip install .
python -m unittest discover -s tests -t . -v
```

Most tests run without TensorFlow. `tests/test_consistency.py` runs only when TensorFlow is installed: it compares preprocessing and predictions against the original `stego_gui.py` code. To include your own images, set `STEGOABODY_SAMPLE_DIR=/path/to/images`.

## License

Released under the [MIT License](LICENSE). Check the license of the dataset used to train the model before redistributing the model file outside this project.
