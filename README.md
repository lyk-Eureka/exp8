
-----

# Noise2Void (N2V) Image Denoising Analysis

This repository contains a PyTorch implementation and analysis of the **Noise2Void (N2V)** algorithm, a self-supervised learning strategy for image denoising. Unlike supervised methods, N2V learns to denoise directly from noisy images by employing a blind-spot network architecture.

## 🌟 Features

  * **Self-Supervised Learning**: No clean ground-truth images required for training.
  * **Dual Noise Models**: Supports evaluation on both **Gaussian** ($\sigma=25$) and **Poisson** noise.
  * **Multi-Dataset Support**: Integrated benchmarks for **Set14** and **DIV2K** (high-resolution) datasets.
  * **Efficient Architecture**: Implementation based on a optimized **U-Net** with blind-spot masking.

-----

## 📊 Experimental Results

### Qualitative Analysis

The model effectively suppresses grain while preserving structural edges and fine textures across different noise types.

> *Figure 1: Comparison of Original, Noisy, and Denoised (N2V) images for DIV2K and Set14.*

### Training Dynamics

The training process demonstrates rapid convergence within 20 epochs. The blind-spot strategy effectively prevents the network from learning a trivial identity mapping.

| Dataset | Noise Type | Final Loss | Training Time |
| :--- | :--- | :--- | :--- |
| Set14 | Gaussian | 0.0128 | \~9s |
| DIV2K | Gaussian | 0.0041 | \~35s |
| Set14 | Poisson | 0.0121 | \~8s |
| DIV2K | Poisson | 0.0058 | \~35s |

-----

## 🛠️ Installation & Usage

### 1\. Requirements

  * Python 3.8+
  * PyTorch
  * OpenCV
  * Matplotlib, NumPy

### 2\. Project Structure

```text
.
├── dataset.py      # N2V Data loader with blind-spot masking logic
├── model.py        # U-Net architecture implementation
├── train_n2v.py    # Main training and evaluation script
└── results/        # Saved denoising comparisons
```

### 3\. Training

To start the training process for all tasks (Set14/DIV2K with Gaussian/Poisson noise), simply run:

```bash
python train_n2v.py
```

The script will automatically process the datasets, save the `.pth` model weights, and generate visual comparison plots in your designated save directory.

-----

## 🧠 Methodology

The implementation follows the Noise2Void principle where the network predicts the intensity of a pixel based solely on its neighborhood.

1.  **Masking**: A small percentage of pixels are masked and replaced with neighbors.
2.  **Training**: The network minimizes the MSE loss between the predicted value and the original noisy pixel at the masked locations.
3.  **Inference**: The blind-spot property allows the network to estimate the underlying clean signal by filtering out pixel-wise independent noise.

## 📜 License

This project is for educational and research purposes.

-----

