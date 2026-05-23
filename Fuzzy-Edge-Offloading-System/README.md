## Overview

This project implements a Fuzzy Logic–based task offloading system for Mobile Edge Computing (MEC) environments.

The system simulates multiple User Equipments (UEs) and Edge Servers where computational tasks can either:

- Execute locally on the user device
- Be offloaded to edge servers

A Fuzzy Logic Controller is used to intelligently decide whether tasks should be processed locally or offloaded based on:

- Task size
- Local queue congestion
- Edge server workload

The project demonstrates the application of:

- Fuzzy Logic Systems
- Mobile Edge Computing (MEC)
- Intelligent Task Scheduling
- Computational Optimization
- Queue-aware Decision Making

---

# Project Goals

The main objectives of this project are:

- Simulate a realistic MEC environment
- Reduce computation delay and energy consumption
- Design an intelligent offloading strategy
- Compare fuzzy-based decisions against baseline methods
- Analyze system performance under dynamic workloads

---

# Features

- Mobile Edge Computing simulation
- Multi-user environment
- Multiple edge servers
- Queue-aware scheduling
- Fuzzy Logic Controller implementation
- Local vs Edge computation decision system
- Delay and energy consumption modeling
- Baseline algorithm comparison
- System performance tracking
- Visualization and analysis

---

# Technologies Used

- Python
- NumPy
- Matplotlib
- Scikit-Fuzzy
- Jupyter Notebook

---

# System Architecture

The simulated environment includes:

## User Equipments (UEs)

Each UE can:

- Process tasks locally
- Offload tasks to edge servers
- Maintain local processing queues

## Edge Servers

Edge servers:

- Receive offloaded tasks
- Process workloads
- Maintain edge-side queues

## Fuzzy Controller

The fuzzy controller dynamically decides:

- Whether to offload tasks
- Which execution strategy minimizes cost

---

# Simulation Parameters

Example system configuration:

```text
Number of User Equipments: 3
Number of Edge Servers: 2
Time Slots: 200
Transmission Rate: 14 Mbps
Local CPU Capacity: 2.6 GHz
Edge CPU Capacity: 41.8 GHz
```

---

# Fuzzy Logic System

## Input Variables

The fuzzy controller uses:

- Task Size
- Local Queue Load
- Edge Queue Load

## Output Variable

- Offloading Preference

---

# Fuzzy Membership Functions

The project defines fuzzy membership functions such as:

## Task Size

- Small
- Medium
- Large

## Queue Status

- Low
- Medium
- High

## Offloading Decision

- Local Processing
- Partial Preference
- Edge Offloading

---

# Fuzzy Inference Rules

Example rule logic:

```text
IF task size is large
AND local queue is high
AND edge queue is low
THEN prefer edge offloading
```

The controller evaluates multiple fuzzy rules to determine the optimal execution strategy.

---

# Baseline Methods

The fuzzy agent is compared with baseline approaches including:

- Random Action Selection
- Local-Only Processing

This allows performance evaluation against non-intelligent strategies.

---

# Performance Metrics

The system evaluates:

- Total Delay
- Energy Consumption
- Queue Backlog
- Offloading Efficiency
- System Stability

---

# Environment Workflow

The simulation pipeline follows these steps:

1. Generate tasks
2. Observe queue states
3. Apply fuzzy inference
4. Select execution action
5. Process tasks
6. Update queues
7. Measure delay and energy
8. Repeat for multiple time slots

---

# Project Structure

```text
fuzzy-edge-offloading-system/
│
├── fuzzy_edge_offloading.ipynb
└── README.md
```

---

# Visualization

The project includes visual analysis of:

- Delay trends
- Energy consumption
- Queue dynamics
- System behavior over time

Implemented using Matplotlib.

---

# Mathematical Concepts

This project applies concepts from:

- Fuzzy Logic
- Mobile Edge Computing
- Queue Theory
- Resource Scheduling
- Computational Optimization
- Intelligent Decision Systems

---

# Why This Project Matters

This project demonstrates how intelligent decision-making systems can optimize computational workloads in distributed environments.

It combines:

- AI-based reasoning
- Networking concepts
- Resource management
- Optimization techniques

which are widely used in:

- Edge AI
- IoT systems
- Smart networks
- Real-time distributed computing

---

# Getting Started

## Requirements

- Python 3.x

## Install Dependencies

```bash
pip install numpy matplotlib scikit-fuzzy
```

---

# Run the Project

## Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
fuzzy_edge_offloading.ipynb
```

and run all cells.

---

# Future Improvements

Potential future improvements include:

- Reinforcement Learning integration
- Deep Q-Network (DQN) offloading
- Adaptive fuzzy systems
- Dynamic edge selection
- Multi-objective optimization
- Real-time network simulation
- Wireless channel modeling
- Cloud-edge hybrid architecture
- Deep Reinforcement Learning scheduling

---

# Learning Outcomes

Through this project, I practiced:

- Fuzzy Logic Controller design
- Intelligent scheduling systems
- Edge computing simulation
- Queue-aware optimization
- Computational resource management
- AI-based decision systems
- Performance evaluation
- Simulation-based experimentation

---

# Applications

The implemented concepts are applicable to:

- Mobile Edge Computing
- IoT Systems
- Smart Cities
- Distributed AI Systems
- Network Optimization
- Intelligent Scheduling
- Real-Time Systems

---

# Author

YasaminZahra Javadzadeh

Computer Engineering Student  
Iran University of Science and Technology