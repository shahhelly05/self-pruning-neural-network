# Self-Pruning Neural Network (AI Engineering Case Study)

## 🚀 Overview

This project implements a **self-pruning neural network** that learns to remove its own unnecessary connections during training.

Instead of pruning weights after training, the model uses a **learnable gating mechanism** combined with sparsity regularization to dynamically prune weights while learning.

---

## 🧠 Key Idea

Each weight in the network is associated with a learnable **gate parameter**:

* Gates are computed using a sigmoid function → values between 0 and 1

* Effective weights are computed as:

  pruned_weight = weight × gate

* If a gate approaches **0**, the corresponding weight is effectively removed

---

## 🏗️ Architecture

* Custom `PrunableLinear` layer
* Fully connected neural network:

  * Input → 512 → 256 → Output (10 classes)
* Activation: ReLU
* Dataset: CIFAR-10

---

## ⚙️ Training Details

* Optimizer: Adam

* Loss Function:

  Total Loss = CrossEntropy Loss + λ × Sparsity Loss

* Sparsity Loss:

  mean(gates)

* Multiple λ values are tested to analyze the trade-off between accuracy and sparsity.

---

## 📊 Results

| Lambda | Test Accuracy (%) | Sparsity (%) |
| ------ | ----------------- | ------------ |
| 0.01   | 54.88             | 18.33        |
| 0.1    | 54.41             | 19.76        |
| 0.5    | 54.10             | 24.08        |

---

## 🔍 Observations

* Increasing λ increases sparsity (more pruning)
* Model maintains stable accuracy despite pruning
* Indicates redundancy in neural network weights
* Demonstrates effectiveness of self-pruning

---

## 📈 Gate Distribution

A histogram of gate values is generated:

* Large concentration near **0 → pruned weights**
* Remaining values represent important connections

Saved as:
gate_distribution.png

---

## 🛠️ How to Run

### 1. Install dependencies

```bash
pip install torch torchvision matplotlib
```

---

### 2. Run the script

```bash
python train.py
```

---

### 3. Output

* Training logs (loss, accuracy, sparsity)
* Saved plot:

  * `gate_distribution.png`

---

## 📂 Project Structure

```
self_pruning_nn/
│── train.py
│── report.md
│── README.md
│── gate_distribution.png
│── requirements.txt
```

---

## 🎯 Key Takeaways

* Neural networks contain redundant parameters
* Self-pruning enables efficient model compression
* Sparsity can be achieved during training itself
* Trade-off between model size and accuracy can be controlled via λ

---

## ⭐ Final Note

This implementation showcases how neural networks can **adapt their own structure during training**, making them more efficient without significant loss in performance.

---
