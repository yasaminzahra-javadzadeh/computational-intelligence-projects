# Decision Tree From Scratch

## Overview

This project implements a Decision Tree classifier from scratch in Python without using machine learning libraries for the core algorithm.

The model is trained on an airline passenger satisfaction dataset and supports classification using both Gini Index and Information Gain criteria.

The project demonstrates the implementation of fundamental machine learning concepts including data preprocessing, entropy calculation, Gini impurity, recursive tree construction, and prediction evaluation.

---

# Features

- Decision Tree implementation from scratch
- Gini Index and Information Gain support
- Recursive tree construction
- Custom prediction system
- Data preprocessing and discretization
- Train / Validation / Test splitting
- Tree visualization in console
- Accuracy evaluation

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

---

# Project Structure

```text
decision-tree-from-scratch/
│
├── decision_tree.py
├── Airplane.csv
└── README.md
```

---

# Dataset

The project uses an airline passenger satisfaction dataset containing features such as:

- Gender
- Customer Type
- Age
- Flight Distance
- Travel Type
- Flight Delays
- Passenger Satisfaction

Categorical and numerical attributes are preprocessed before training.

---

# How It Works

The algorithm performs the following steps:

1. Data preprocessing and discretization
2. Train/validation/test splitting
3. Feature selection using:
   - Gini Index
   - Information Gain
4. Recursive Decision Tree construction
5. Prediction generation
6. Accuracy evaluation

The tree is built recursively until stopping conditions such as maximum depth or minimum sample size are reached.

---

# Getting Started

## Requirements

- Python 3.x

## Install Dependencies

```bash
pip install pandas numpy matplotlib scikit-learn
```

## Run

```bash
python decision_tree.py
```

---

# Example Output

```text
Train Accuracy: 95.12%
Validation Accuracy: 93.47%
Test Accuracy: 92.88%
```

---

# Future Improvements

- Support for continuous splitting
- Tree pruning
- Random Forest implementation
- Graphical tree visualization
- Additional evaluation metrics
- Cross-validation support

---

# Author

YasaminZahra Javadzadeh

Computer Engineering Student  
Iran University of Science and Technology