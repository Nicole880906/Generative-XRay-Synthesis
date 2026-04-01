# Generative X-Ray Synthesis: Beta-VAE vs. VQ-VAE

This repository implements two distinct generative architectures—**Beta-Variational Autoencoder (Beta-VAE)** and **Vector Quantized-Variational Autoencoder (VQ-VAE)**—trained to reconstruct and generate Chest X-ray images.

## Project Overview
The goal of this project is to explore how continuous latent distributions (Beta-VAE) compare against discrete codebook representations (VQ-VAE) when modeling high-resolution medical data. 

## Architectures

### 1. Beta-VAE (`beta_vae.py`)
- **Latent Space**: Continuous Gaussian Distribution.
- **Key Feature**: Controlled disentanglement via the $\beta$ hyperparameter, which weights the KL-Divergence loss.
- **Reparameterization**: Uses the standard stochastic sampling trick to enable backpropagation.

### 2. VQ-VAE (`vq_vae.py`)
- **Latent Space**: Discrete Codebook.
- **Key Feature**: Maps encoder outputs to the nearest vectors in a learned 512-embedding codebook.
- **Vector Quantizer**: Implements commitment loss to ensure stable training of the discrete latent space.

## Repository Structure
```text
.
├── beta_vae.py       # Beta-VAE Model architecture
├── vq_vae.py         # VQ-VAE Model architecture
├── train_beta.py     # Training loop for Beta-VAE
├── train_vq.py       # Training loop for VQ-VAE
├── beta/             # Saved Beta-VAE models and epoch samples
├── vq/               # Saved VQ-VAE models and epoch samples
└── data/             # Dataset directory (Chest X-ray images)
```

## Setup & Installation
Ensure you have PyTorch installed with support for your local hardware (optimized for mps on Apple Silicon).
```text
pip install torch torchvision matplotlib
```

## Training the Models
To train the Beta-VAE (includes reconstruction and random sampling):
```text
python train_beta.py
```

To train the VQ-VAE (includes reconstruction and codebook updates):
```text
python train_vq.py
```

## Training Visualization
Both training scripts automatically generate:
1. Loss Curves: A .png file showing the convergence of MSE and KLD/VQ losses.
2. Epoch Samples: Image grids saved every epoch to visualize the improvement in reconstruction quality.