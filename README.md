# Fashion-MNIST CNN Classification

A PyTorch residual CNN for image classification on the Fashion-MNIST dataset.

## Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) contains 70,000 grayscale images (28x28) of clothing items in 10 classes: 60,000 for training and 10,000 for testing.

Classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.

The dataset is downloaded automatically into the `dados/` folder on the first run.

## Requirements

- Python 3
- PyTorch
- torchvision

## Installation

```bash
git clone https://github.com/rodrigoroelsonDev/Fashion-MNIST-CNN-classification.git
cd Fashion-MNIST-CNN-classification
pip install -r requirements.txt
```

## Usage

```bash
python MNIST_classification.py
```

The script uses a GPU (CUDA) if available, otherwise the CPU.

## Training configuration

| Parameter     | Value |
|---------------|-------|
| Batch size    | 64    |
| Epochs        | 3     |
| Learning rate | 0.001 |
| Random seed   | 43    |

## Results

Average training loss per epoch:

| Epoch | Average loss |
|-------|--------------|
| 1     | 0.50         |
| 2     | 0.29         |
| 3     | 0.24         |

**Test accuracy: 90.42%**

## Author

[rodrigoroelsonDev](https://github.com/rodrigoroelsonDev)
