# Customer Churn Prediction – Deep Learning from Scratch

This project implements a **deep neural network from scratch using only NumPy** to predict customer churn for a subscription-based service.

The goal of this project is to deeply understand how neural networks work internally by manually implementing all core components without using high-level frameworks like TensorFlow or PyTorch.

---

##  Project Overview

- **Problem**: Predict whether a customer will churn (leave) or stay
- **Type**: Binary classification
- **Approach**: Fully connected deep neural network
- **Frameworks used**: None (NumPy only)

---

##  Concepts Implemented

- Forward propagation
- Backpropagation
- Gradient Descent
- ReLU activation (hidden layers)
- Sigmoid activation (output layer)
- Binary Cross-Entropy loss
- Data normalization
- Vanishing gradient awareness
- Modular Python project structure

---

##  How It Works

1. Input data is normalized to stabilize training
2. Data passes through two hidden layers using ReLU activation
3. Output layer uses Sigmoid to produce churn probability
4. Binary Cross-Entropy measures prediction error
5. Gradients are computed using backpropagation
6. Weights are updated using gradient descent
7. Loss decreases over epochs, confirming learning

---

##  Exemple Output

Epoch 0   | Loss: 0.6932
Epoch 100 | Loss: 0.0533
Epoch 500 | Loss: 0.0042
Epoch 900 | Loss: 0.0022

