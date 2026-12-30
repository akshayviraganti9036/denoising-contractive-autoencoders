# Denoising and Contractive Autoencoders

A PyTorch implementation of a Denoising Autoencoder (DAE) and a Contractive
Autoencoder (CAE), based on the Neural Networks and Deep Learning course
experiment (22CS73).

## Dataset
- scikit-learn handwritten digits dataset
- 1,797 grayscale images, each 8 × 8 pixels
- Pixel values normalized to [0, 1]
- Stratified 80:20 train/test split (1,437 training and 360 test images)

## Models
- **DAE:** receives Gaussian-noise-corrupted images and learns to reconstruct
  the clean images.
- **CAE:** reconstructs clean inputs while applying a Jacobian-based
  contractive penalty to the sigmoid encoder.

## Requirements
- Python 3.10+
- PyTorch
- NumPy
- Matplotlib
- scikit-learn

## Setup

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python run_experiment.py
```

The script trains both models for 10 epochs and writes:
- `models/denoising_autoencoder.pt`
- `models/contractive_autoencoder.pt`
- `outputs/dae_loss.png`
- `outputs/cae_loss.png`
- `outputs/reconstruction_comparison.png`
- `experiment_results.json`

## Evaluation
The script reports test reconstruction mean squared error (MSE). Run the
program to obtain results for your machine and environment; do not treat
example values in a report as a substitute for an actual run.

## Project structure

```text
denoising-contractive-autoencoders/
├── run_experiment.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/       # generated model weights (ignored by Git)
└── outputs/      # generated plots (ignored by Git)
```
