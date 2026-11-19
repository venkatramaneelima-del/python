import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path

# =====================================
# 1. PROJECT PATH
# =====================================

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

print("Task 1 Started")
print("Reports folder:", REPORTS_DIR)


# =====================================
# 2. ACTIVATION FUNCTIONS
# =====================================

def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def softmax(x):
    exp_values = np.exp(x - np.max(x))
    return exp_values / np.sum(exp_values)


print("\nActivation Functions")
print("ReLU:", relu(-5))
print("Sigmoid:", sigmoid(0))
print("Softmax:", softmax(np.array([2.0, 1.0, 0.1])))


# =====================================
# 3. LOSS FUNCTIONS
# =====================================

def mse_loss(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_pred):
    epsilon = 1e-12
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.sum(y_true * np.log(y_pred))


y_true = np.array([1, 0, 1])
y_pred = np.array([0.9, 0.2, 0.8])

print("\nLoss Functions")
print("MSE:", mse_loss(y_true, y_pred))

print("Cross Entropy:",
      cross_entropy(
          np.array([1, 0, 0]),
          np.array([0.7, 0.2, 0.1])
      ))


# =====================================
# 4. XOR DATASET
# =====================================

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

Y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)


# =====================================
# 5. INITIALIZE NEURAL NETWORK
# =====================================

np.random.seed(42)

W1 = np.random.randn(2, 4)
b1 = np.zeros((1, 4))

W2 = np.random.randn(4, 1)
b2 = np.zeros((1, 1))

learning_rate = 0.5
epochs = 5000

loss_history = []


# =====================================
# 6. TRAIN XOR NEURAL NETWORK
# =====================================

for epoch in range(epochs):

    # Forward propagation
    hidden = sigmoid(np.dot(X, W1) + b1)

    output = sigmoid(np.dot(hidden, W2) + b2)

    # Calculate loss
    loss = mse_loss(Y, output)

    loss_history.append(loss)

    # Backpropagation
    output_delta = (
        2 * (output - Y) / Y.size
        * output * (1 - output)
    )

    hidden_delta = (
        np.dot(output_delta, W2.T)
        * hidden * (1 - hidden)
    )

    # Update weights and biases
    W2 -= learning_rate * np.dot(hidden.T, output_delta)

    b2 -= learning_rate * np.sum(
        output_delta, axis=0, keepdims=True
    )

    W1 -= learning_rate * np.dot(X.T, hidden_delta)

    b1 -= learning_rate * np.sum(
        hidden_delta, axis=0, keepdims=True
    )


# Final predictions
hidden = sigmoid(np.dot(X, W1) + b1)
predictions = sigmoid(np.dot(hidden, W2) + b2)

print("\nXOR Neural Network Results")
print("Actual values:")
print(Y.ravel())

print("Predicted values:")
print(predictions.ravel().round(3))


# =====================================
# 7. PLOT LOSS CURVE
# =====================================

plt.figure(figsize=(8, 5))

plt.plot(loss_history)

plt.title("XOR Neural Network Loss Curve")
plt.xlabel("Epochs")
plt.ylabel("MSE Loss")

plt.grid(True)
plt.tight_layout()

plt.savefig(REPORTS_DIR / "loss_curve.png")

plt.close()

print("\nLoss curve saved successfully!")


# =====================================
# 8. PYTORCH AUTOGRAD
# =====================================

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

x = torch.tensor(2.0)
target = torch.tensor(10.0)

prediction = w * x + b

loss = (prediction - target) ** 2

loss.backward()

print("\nPyTorch Autograd Results")

print("Weight gradient:", w.grad.item())
print("Bias gradient:", b.grad.item())


# =====================================
# 9. LEARNING RATE COMPARISON
# =====================================

def train_with_lr(lr, epochs=5000):

    np.random.seed(42)

    w1 = np.random.randn(2, 4)
    bias1 = np.zeros((1, 4))

    w2 = np.random.randn(4, 1)
    bias2 = np.zeros((1, 1))

    losses = []

    for epoch in range(epochs):

        # Forward propagation
        h = sigmoid(X @ w1 + bias1)

        out = sigmoid(h @ w2 + bias2)

        # Loss
        current_loss = mse_loss(Y, out)

        losses.append(current_loss)

        # Backpropagation
        od = (
            2 * (out - Y) / Y.size
            * out * (1 - out)
        )

        hd = (od @ w2.T) * h * (1 - h)

        # Weight updates
        w2 -= lr * (h.T @ od)
        bias2 -= lr * np.sum(od, axis=0, keepdims=True)

        w1 -= lr * (X.T @ hd)
        bias1 -= lr * np.sum(hd, axis=0, keepdims=True)

    return losses


loss_001 = train_with_lr(0.01)
loss_05 = train_with_lr(0.5)
loss_5 = train_with_lr(5)


# Plot comparison
plt.figure(figsize=(9, 5))

plt.plot(loss_001, label="Learning Rate 0.01")
plt.plot(loss_05, label="Learning Rate 0.5")
plt.plot(loss_5, label="Learning Rate 5")

plt.title("Learning Rate Comparison")
plt.xlabel("Epochs")
plt.ylabel("MSE Loss")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    REPORTS_DIR / "learning_rate_comparison.png"
)

plt.close()

print("Learning rate comparison saved successfully!")


# =====================================
# 10. THEORY EXPLANATIONS
# =====================================

print("\nTHEORY CONCEPTS")

print("\n1. Dropout:")
print("Dropout randomly disables neurons during training.")
print("It helps prevent overfitting.")

print("\n2. Batch Normalization:")
print("BatchNorm normalizes layer activations.")
print("It helps stabilize neural network training.")

print("\n3. Early Stopping:")
print("Early stopping monitors validation performance.")
print("It stops training when validation performance stops improving.")


# =====================================
# 11. FINAL REPORT
# =====================================

print("\n================================")
print("TASK 1 COMPLETED")
print("================================")

print("Total epochs:", epochs)
print("Final XOR loss:", loss_history[-1])

print("\nGenerated report files:")

for file in REPORTS_DIR.iterdir():
    print(file.name)

print("\nAll Task 1 operations finished!")