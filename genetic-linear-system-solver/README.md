# Genetic Linear System Solver

## Overview

This project implements Genetic Algorithm-based solvers for systems of linear equations with different numbers of variables.

The repository contains separate implementations for:

- 2-variable systems
- 3-variable systems
- 4-variable systems

Each solver uses evolutionary optimization techniques such as selection, crossover, mutation, and elitism to approximate solutions for linear systems.

The project demonstrates the practical application of Genetic Algorithms in mathematical optimization and computational problem solving using Python.

---

# Features

- Solves systems of linear equations using Genetic Algorithms
- Separate implementations for 2D, 3D, and 4D systems
- Roulette wheel parent selection
- Mutation and crossover operations
- Elite preservation strategy
- Fitness-based optimization
- Configurable population and generation sizes

---

# Technologies Used

- Python
- Genetic Algorithms
- Evolutionary Computation

---

# Project Structure

```text
genetic-linear-system-solver/
│
├── ga_linear_solver_2d.py
├── ga_linear_solver_3d.py
├── ga_linear_solver_4d.py
└── README.md
```

---

# How It Works

The algorithm follows these steps:

1. Generate a random population
2. Evaluate fitness values
3. Select parents using roulette wheel selection
4. Generate offspring through crossover
5. Apply mutation
6. Preserve elite individuals
7. Repeat for multiple generations
8. Return the best approximate solution

---

# Example Input

```text
2*x + y - z = 5
x - 3*y + 2*z = 1
4*x + y + z = 10
```

---

# Getting Started

## Requirements

- Python 3.x

## Run Examples

### 2-variable solver

```bash
python ga_linear_solver_2d.py
```

### 3-variable solver

```bash
python ga_linear_solver_3d.py
```

### 4-variable solver

```bash
python ga_linear_solver_4d.py
```

---

# Future Improvements

- Support for n-variable systems
- Faster convergence methods
- Parallel processing
- Graphical visualization

---

# Author

YasaminZahra Javadzadeh

Computer Engineering Student  
Iran University of Science and Technology
