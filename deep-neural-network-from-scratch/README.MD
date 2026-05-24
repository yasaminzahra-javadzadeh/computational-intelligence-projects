# Deep Neural Network From Scratch

## Overview

This project implements a Deep Feedforward Neural Network completely from scratch in Python for handwritten digit classification using the MNIST dataset.

The objective of the project is to understand and implement the fundamental mathematical and computational concepts behind deep learning without relying on high-level deep learning frameworks such as TensorFlow or PyTorch.

All core neural network operations including forward propagation, backpropagation, activation functions, parameter initialization, gradient descent optimization, regularization, and loss computation are manually implemented using NumPy.

The project demonstrates practical knowledge of:

- Deep Learning
- Neural Network Mathematics
- Gradient-Based Optimization
- Matrix Computation
- Machine Learning Fundamentals
- Scientific Computing

---

# Project Goals

The main goals of this project are:

- Implement a deep neural network from scratch
- Understand the mathematics behind backpropagation
- Build a complete training pipeline manually
- Explore optimization and regularization techniques
- Train and evaluate a classifier on the MNIST dataset
- Analyze convergence and learning behavior

---

# Features

- Deep fully connected neural network
- Manual backpropagation implementation
- ReLU activation function
- Softmax output layer
- Cross-entropy loss computation
- Mini-batch gradient descent
- L2 regularization
- One-hot label encoding
- Accuracy evaluation
- Loss visualization
- Matrix-based implementation using NumPy
- Multi-layer architecture support

---

# Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook

---

# Dataset

The project uses the MNIST handwritten digit dataset.

## Dataset Characteristics

- 70,000 grayscale handwritten digit images
- 28×28 image resolution
- 10 output classes (digits 0–9)

## Dataset Split

- Training Set
- Test Set

The images are normalized before training to improve convergence and optimization stability.

---

# Neural Network Architecture

The implemented neural network uses a deep feedforward architecture:

```text
Input Layer:      784 neurons
Hidden Layer 1:   256 neurons
Hidden Layer 2:   128 neurons
Hidden Layer 3:    64 neurons
Hidden Layer 4:    32 neurons
Output Layer:      10 neurons
```

## Activation Functions

- ReLU activation for hidden layers
- Softmax activation for output layer

---

# Implemented Components

The following neural network components are implemented manually:

## Data Processing

- Dataset loading
- Input normalization
- One-hot encoding

## Neural Network Core

- Weight initialization
- Bias initialization
- Forward propagation
- Layer computations
- Prediction generation

## Optimization

- Backpropagation
- Gradient computation
- Gradient descent updates
- Mini-batch training
- L2 regularization

## Evaluation

- Accuracy calculation
- Loss tracking
- Performance monitoring

---

# Mathematical Concepts

This project implements several important deep learning concepts including:

- Gradient Descent
- Chain Rule
- Backpropagation
- Matrix Multiplication
- Cross-Entropy Loss
- Nonlinear Activation Functions
- Softmax Classification
- Regularization Techniques

---

# Why From Scratch?

The neural network was implemented manually to better understand:

- How gradients propagate through layers
- How neural networks learn
- Optimization dynamics
- Matrix-based computation
- Internal mechanics of deep learning systems

This approach provides a deeper understanding of neural network training compared to using high-level frameworks directly.

---

# Training Workflow

The training pipeline follows these steps:

1. Load MNIST dataset
2. Normalize image data
3. Convert labels using one-hot encoding
4. Initialize network parameters
5. Perform forward propagation
6. Compute loss
7. Apply backpropagation
8. Update weights and biases
9. Repeat training for multiple epochs
10. Evaluate performance on test data

---

# Hyperparameters

Example training configuration:

```text
Learning Rate: 0.09
Batch Size: 100
Epochs: 20
Regularization: L2
```

---

# Project Structure

```text
deep-neural-network-from-scratch/
│
├── project.ipynb
├── mnist_train.csv
├── mnist_test.csv
└── README.md
```

---

# Visualization

The project includes visualization of:

- Training loss curves
- Learning progression
- Convergence behavior

Visualization is implemented using Matplotlib.

---

# Example Results

Example model performance:

```text
Train Accuracy: 97%+
Test Accuracy: 95%+
```

Actual performance may vary depending on hyperparameters and training configuration.

---

# Getting Started

## Requirements

- Python 3.x

## Install Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

---

# Running the Project

## Open Jupyter Notebook

```bash
jupyter notebook
```

## Run the notebook

Open:

```text
project.ipynb
```

and execute all cells.

---

# Applications

The implemented techniques are applicable to:

- Image Classification
- Pattern Recognition
- Deep Learning Education
- Neural Computation
- AI Research
- Machine Learning Systems

---

# Future Improvements

Potential future improvements include:

- Convolutional Neural Networks (CNNs)
- Dropout regularization
- Batch normalization
- Adam optimizer
- RMSProp optimizer
- GPU acceleration
- Model checkpointing
- Early stopping
- Confusion matrix visualization
- Real-time training metrics
- Hyperparameter tuning framework

---

# Learning Outcomes

Through this project, I practiced:

- Deep learning fundamentals
- Neural network mathematics
- Backpropagation implementation
- Matrix-based optimization
- Scientific computing
- Gradient-based learning
- Machine learning experimentation
- Numerical computation with NumPy

---

# Dataset

MNIST dataset files are not included in this repository due to GitHub file size limitations.

You can download the dataset from:
https://www.kaggle.com/datasets/oddrationale/mnist-in-csv

---

# Author

YasaminZahra Javadzadeh

Computer Engineering Student  
Iran University of Science and Technology