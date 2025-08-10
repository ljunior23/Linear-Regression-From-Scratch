# Linear Regression Implementation

A simple Python implementation of Linear Regression using Gradient Descent optimization.

## Overview

This project implements linear regression from scratch using NumPy. It demonstrates the mathematical concepts behind linear regression by:
- Generating synthetic data
- Implementing gradient descent optimization
- Computing evaluation metrics (MSE and R-squared)

## Features

- Synthetic data generation with controlled parameters
- Gradient descent optimization algorithm
- Model evaluation metrics:
  - Mean Squared Error (MSE)
  - R-squared (R²) Score

## Requirements

- Python 3.x
- NumPy

## Implementation Details

The implementation includes:
- Linear regression model with bias term
- Gradient descent optimizer with configurable learning rate and iterations
- Model evaluation functions
- Random seed for reproducible results

## Usage

1. Make sure you have NumPy installed:
```bash
pip install numpy
```

2. Run the script:
```bash
python mini_project.py
```

The script will:
1. Generate synthetic data with a known relationship
2. Train the model using gradient descent
3. Print the optimized parameters and evaluation metrics

## Parameters

- Learning Rate: 0.1
- Number of Iterations: 100
- Data Points: 100
- True Relationship: y = 4 + 3x + noise

## Output

The script outputs:
- Optimized model parameters (theta)
- Mean Squared Error (MSE)
- R-squared (R²) score
