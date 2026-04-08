# CNN from Scratch

This repository contains a complete from-scratch implementation of a Convolutional Neural Network (CNN) in Python using only NumPy and SciPy.

## Overview

This implementation provides all the essential components needed to build and train convolutional neural networks without relying on deep learning frameworks like TensorFlow or PyTorch. It's designed for educational purposes and understanding the inner workings of CNNs.

## Features

- **Convolutional Layers**: Support for 1D and 2D convolutions with customizable stride and kernel shapes
- **Pooling Layers**: Max pooling for downsampling
- **Activation Functions**: ReLU and SoftMax
- **Fully Connected Layers**: Dense layers for classification
- **Optimization**: Various optimizers including SGD, Adam, etc.
- **Loss Functions**: Cross-entropy and other loss functions
- **Initializers**: Different weight initialization strategies

## Project Structure

```
src_to_implement/
├── NeuralNetwork.py          # Main neural network class
├── NeuralNetworkTests.py     # Unit tests for the neural network
├── SoftConvTests.py          # Additional soft tests for debugging
├── Layers/
│   ├── Base.py              # Base layer class
│   ├── Conv.py              # Convolutional layer
│   ├── Pooling.py           # Pooling layer
│   ├── ReLU.py              # ReLU activation
│   ├── SoftMax.py           # SoftMax activation
│   ├── FullyConnected.py    # Fully connected layer
│   ├── Flatten.py           # Flatten layer
│   ├── Helpers.py           # Helper functions
│   └── Initializers.py      # Weight initializers
└── Optimization/
    ├── Loss.py              # Loss functions
    └── Optimizers.py        # Optimization algorithms
```

## Requirements

- Python 3.6+
- NumPy
- SciPy

Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Here's a basic example of how to use the CNN implementation:

```python
from src_to_implement.NeuralNetwork import NeuralNetwork
from src_to_implement.Layers import *
from src_to_implement.Optimization import *

# Define your network architecture
layers = [
    Conv((1, 1), (3, 5, 5), 6),  # 6 filters of 5x5
    ReLU(),
    Pooling((2, 2), (2, 2)),      # 2x2 max pooling
    Flatten(),
    FullyConnected(10)            # 10 output classes
]

# Create network with optimizer
optimizer = Adam(learning_rate=0.001)
network = NeuralNetwork(optimizer, Xavier(), Constant(0.1))

# Add layers
for layer in layers:
    network.append_layer(layer)

# Train the network (requires data layer and loss layer setup)
# ... training code ...
```

## Testing

Run the unit tests:
```bash
python -m pytest src_to_implement/NeuralNetworkTests.py
```

Run the soft tests for debugging:
```bash
python src_to_implement/SoftConvTests.py
```

## Contributing

This is an educational implementation. Feel free to contribute improvements, bug fixes, or additional features.

## License

This project is for educational purposes. Please check the original source for licensing information.