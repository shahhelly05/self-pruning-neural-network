# Self-Pruning Neural Network

## 1. Introduction

In many real-world scenarios, deploying large neural networks is constrained by memory and computational limitations. To address this, pruning techniques are used to remove less important connections and create efficient models.

In this project, we implement a **self-pruning neural network** that learns to prune its own weights during training using a learnable gating mechanism and sparsity regularization.

---

## 2. Methodology

### 2.1 Prunable Linear Layer

A custom layer `PrunableLinear` is implemented instead of the standard linear layer.

Each weight is associated with a learnable parameter called `gate_scores`. These are transformed using a sigmoid function:

gates = sigmoid(gate_scores)

The effective weights used during forward propagation are:

pruned_weights = weight × gates

If a gate value approaches zero, the corresponding weight is effectively removed (pruned).

---

### 2.2 Sparsity Regularization

To encourage pruning, a sparsity loss term is added to the total loss function:

Total Loss = Classification Loss + λ × Sparsity Loss

The sparsity loss is defined as:

Sparsity Loss = mean(gates)

Since gate values lie between 0 and 1, minimizing this term encourages many gates to move towards zero, resulting in a sparse network.

---

### 2.3 Training Procedure

* Dataset: CIFAR-10
* Model: Fully connected neural network with prunable layers
* Optimizer: Adam
* Loss Function: Cross-Entropy + Sparsity Regularization
* Training performed for multiple values of λ to analyze trade-offs

---

## 3. Results

| Lambda | Test Accuracy (%) | Sparsity (%) |
| ------ | ----------------- | ------------ |
| 0.01   | 54.88             | 18.33        |
| 0.1    | 54.41             | 19.76        |
| 0.5    | 54.10             | 24.08        |

---

## 4. Analysis

The results demonstrate a clear relationship between the regularization strength (λ) and network sparsity:

* As λ increases, sparsity increases, meaning more weights are pruned
* The model maintains stable accuracy (~54%) even with increased sparsity
* This indicates that many weights in the original network are redundant

The self-pruning mechanism successfully identifies and removes less important connections while preserving model performance.

---

## 5. Gate Distribution Visualization

The histogram of gate values shows a strong concentration near zero, indicating that a significant number of connections have been pruned.

At the same time, some gates retain higher values, representing important connections necessary for accurate predictions.

---

## 6. Conclusion

This project demonstrates that integrating learnable gating mechanisms with sparsity regularization enables neural networks to prune themselves during training.

The approach effectively reduces model complexity while maintaining performance, making it suitable for resource-constrained environments.

---

## 7. Key Takeaways

* Self-pruning can be achieved through learnable gates
* L1-based sparsity encourages removal of weak connections
* Neural networks contain significant redundancy
* Efficient models can be obtained without major loss in accuracy

---
