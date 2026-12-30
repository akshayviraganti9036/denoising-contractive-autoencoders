"""
Denoising and Contractive Autoencoders
Course: Neural Networks and Deep Learning (22CS73)

Run:
    python run_experiment.py

The experiment uses the scikit-learn 8x8 handwritten digits dataset.
"""
import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


SEED = 42
EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
NOISE_FACTOR = 0.35
LATENT_DIM = 32
CONTRACTIVE_LAMBDA = 1e-4
OUTPUT_DIR = "outputs"
MODEL_DIR = "models"


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DenoisingAutoencoder(nn.Module):
    """Maps a noisy 64-dimensional image to a clean reconstruction."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


class ContractiveAutoencoder(nn.Module):
    """Autoencoder with a sigmoid encoder and Jacobian contractive penalty."""

    def __init__(self, lam=CONTRACTIVE_LAMBDA):
        super().__init__()
        self.enc = nn.Linear(64, LATENT_DIM)
        self.dec1 = nn.Linear(LATENT_DIM, 128)
        self.dec2 = nn.Linear(128, 64)
        self.lam = lam

    def forward(self, x):
        z = torch.sigmoid(self.enc(x))
        reconstruction = torch.sigmoid(
            self.dec2(torch.relu(self.dec1(z)))
        )
        return reconstruction, z

    def contractive_penalty(self, z):
        # ||J_f(x)||_F^2 for a sigmoid encoder:
        # sum_j [z_j(1-z_j)]^2 * ||W_j||_2^2
        weight_norm_squared = self.enc.weight.pow(2).sum(dim=1)
        per_sample = (
            (z * (1.0 - z)).pow(2) * weight_norm_squared
        ).sum(dim=1)
        return per_sample.mean()


def make_dataset():
    digits = load_digits()
    images = digits.data.astype(np.float32) / 16.0
    x_train, x_test = train_test_split(
        images,
        test_size=0.2,
        random_state=SEED,
        stratify=digits.target,
    )

    rng = np.random.default_rng(SEED)
    noisy_train = np.clip(
        x_train + rng.normal(0, NOISE_FACTOR, x_train.shape), 0, 1
    ).astype(np.float32)
    noisy_test = np.clip(
        x_test + rng.normal(0, NOISE_FACTOR, x_test.shape), 0, 1
    ).astype(np.float32)

    return x_train, x_test, noisy_train, noisy_test


def train_dae(x_train, x_test, noisy_train, noisy_test, device):
    train_loader = DataLoader(
        TensorDataset(torch.tensor(noisy_train), torch.tensor(x_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    validation_loader = DataLoader(
        TensorDataset(torch.tensor(noisy_test), torch.tensor(x_test)),
        batch_size=256,
        shuffle=False,
    )

    model = DenoisingAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    mse = nn.MSELoss()
    history = []

    for epoch in range(EPOCHS):
        model.train()
        training_losses = []
        for noisy_batch, clean_batch in train_loader:
            noisy_batch = noisy_batch.to(device)
            clean_batch = clean_batch.to(device)
            optimizer.zero_grad()
            prediction = model(noisy_batch)
            loss = mse(prediction, clean_batch)
            loss.backward()
            optimizer.step()
            training_losses.append(loss.item())

        model.eval()
        validation_losses = []
        with torch.no_grad():
            for noisy_batch, clean_batch in validation_loader:
                noisy_batch = noisy_batch.to(device)
                clean_batch = clean_batch.to(device)
                validation_losses.append(
                    mse(model(noisy_batch), clean_batch).item()
                )

        history.append({
            "epoch": epoch + 1,
            "training_mse": float(np.mean(training_losses)),
            "validation_mse": float(np.mean(validation_losses)),
        })
        print(
            f"DAE epoch {epoch + 1:02d}/{EPOCHS} | "
            f"train MSE={history[-1]['training_mse']:.6f} | "
            f"validation MSE={history[-1]['validation_mse']:.6f}"
        )

    model.eval()
    with torch.no_grad():
        predictions = model(torch.tensor(noisy_test, device=device)).cpu().numpy()

    return model, history, predictions


def train_cae(x_train, x_test, device):
    train_loader = DataLoader(
        torch.tensor(x_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    test_tensor = torch.tensor(x_test, device=device)

    model = ContractiveAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    mse = nn.MSELoss()
    history = []

    for epoch in range(EPOCHS):
        model.train()
        total_losses, reconstruction_losses, penalties = [], [], []

        for clean_batch in train_loader:
            clean_batch = clean_batch.to(device)
            optimizer.zero_grad()
            reconstruction, latent = model(clean_batch)
            reconstruction_loss = mse(reconstruction, clean_batch)
            penalty = model.contractive_penalty(latent)
            total_loss = reconstruction_loss + model.lam * penalty
            total_loss.backward()
            optimizer.step()

            total_losses.append(total_loss.item())
            reconstruction_losses.append(reconstruction_loss.item())
            penalties.append(penalty.item())

        model.eval()
        with torch.no_grad():
            test_reconstruction, test_latent = model(test_tensor)
            validation_mse = mse(test_reconstruction, test_tensor).item()
            validation_penalty = model.contractive_penalty(test_latent).item()

        history.append({
            "epoch": epoch + 1,
            "training_total_loss": float(np.mean(total_losses)),
            "training_reconstruction_mse": float(np.mean(reconstruction_losses)),
            "training_contractive_penalty": float(np.mean(penalties)),
            "validation_reconstruction_mse": float(validation_mse),
            "validation_contractive_penalty": float(validation_penalty),
        })
        print(
            f"CAE epoch {epoch + 1:02d}/{EPOCHS} | "
            f"train total loss={history[-1]['training_total_loss']:.6f} | "
            f"validation MSE={validation_mse:.6f}"
        )

    model.eval()
    with torch.no_grad():
        predictions = model(test_tensor)[0].cpu().numpy()

    return model, history, predictions


def save_figures(dae_history, cae_history, x_test, noisy_test,
                 dae_predictions, cae_predictions):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([item["training_mse"] for item in dae_history], label="Training")
    ax.plot([item["validation_mse"] for item in dae_history], label="Validation")
    ax.set_title("Denoising Autoencoder Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "dae_loss.png"), dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        [item["training_total_loss"] for item in cae_history],
        label="Training total loss",
    )
    ax.plot(
        [item["validation_reconstruction_mse"] for item in cae_history],
        label="Validation reconstruction MSE",
    )
    ax.set_title("Contractive Autoencoder Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "cae_loss.png"), dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(4, 8, figsize=(12, 6))
    rows = [
        ("Original", x_test[:8]),
        ("Noisy", noisy_test[:8]),
        ("DAE", dae_predictions[:8]),
        ("CAE", cae_predictions[:8]),
    ]
    for row_index, (label, images) in enumerate(rows):
        for column_index, image in enumerate(images):
            axes[row_index, column_index].imshow(
                image.reshape(8, 8), cmap="gray", vmin=0, vmax=1
            )
            axes[row_index, column_index].axis("off")
            if column_index == 0:
                axes[row_index, column_index].set_ylabel(label)
    fig.tight_layout()
    fig.savefig(
        os.path.join(OUTPUT_DIR, "reconstruction_comparison.png"), dpi=180
    )
    plt.close(fig)


def main():
    set_seed()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Using device: {device}")
    x_train, x_test, noisy_train, noisy_test = make_dataset()

    dae, dae_history, dae_predictions = train_dae(
        x_train, x_test, noisy_train, noisy_test, device
    )
    cae, cae_history, cae_predictions = train_cae(
        x_train, x_test, device
    )

    dae_test_mse = float(np.mean((dae_predictions - x_test) ** 2))
    cae_test_mse = float(np.mean((cae_predictions - x_test) ** 2))

    torch.save(dae.state_dict(), os.path.join(
        MODEL_DIR, "denoising_autoencoder.pt"
    ))
    torch.save(cae.state_dict(), os.path.join(
        MODEL_DIR, "contractive_autoencoder.pt"
    ))

    save_figures(
        dae_history, cae_history, x_test, noisy_test,
        dae_predictions, cae_predictions
    )

    results = {
        "dataset": "scikit-learn digits (1,797 images, 8x8 grayscale)",
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "epochs": EPOCHS,
        "noise_factor": NOISE_FACTOR,
        "device": str(device),
        "dae_test_mse": dae_test_mse,
        "dae_final_train_mse": dae_history[-1]["training_mse"],
        "dae_final_validation_mse": dae_history[-1]["validation_mse"],
        "cae_test_reconstruction_mse": cae_test_mse,
        "cae_final_train_total_loss": cae_history[-1]["training_total_loss"],
        "cae_final_validation_reconstruction_mse":
            cae_history[-1]["validation_reconstruction_mse"],
        "cae_final_validation_contractive_penalty":
            cae_history[-1]["validation_contractive_penalty"],
        "dae_history": dae_history,
        "cae_history": cae_history,
    }

    with open("experiment_results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("\nFinal evaluation results:")
    print(json.dumps(results, indent=2))
    print("\nSaved models in ./models and figures in ./outputs")


if __name__ == "__main__":
    main()
