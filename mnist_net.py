import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml

mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
X, y = mnist.data, mnist.target.astype(int)

X_train, X_test = X[:60000], X[60000:]
y_train, y_test = y[:60000], y[60000:]

# Normalize pixels to 0-1
X_train = X_train / 255.0
X_test  = X_test  / 255.0

def one_hot(y, num_classes=10):
    m = y.shape[0]
    oh = np.zeros((m, num_classes))
    oh[np.arange(m), y] = 1
    return oh

y_train_oh = one_hot(y_train)
y_test_oh  = one_hot(y_test)


def relu(x):
    # Passes positive values unchanged, blocks negative values (sets to 0)
    return np.maximum(0, x)

def softmax(x):
    # Converts 10 raw scores into probabilities that sum to 1
    # Subtract max for numerical stability (avoids overflow in exp)
    exp = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp / np.sum(exp, axis=1, keepdims=True)

def forward(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1       # weighted sum for hidden layer
    a1 = relu(z1)          # hidden layer activation
    z2 = a1 @ W2 + b2      # weighted sum for output layer
    a2 = softmax(z2)       # output probabilities (sums to 1)
    return z1, a1, a2


def loss(y_oh, a2):
    # Categorical cross-entropy
    # clip to avoid log(0) → -infinity
    a2_clipped = np.clip(a2, 1e-15, 1 - 1e-15)
    return -np.mean(np.sum(y_oh * np.log(a2_clipped), axis=1))

def backward(X, y_oh, a1, a2, W2, z1):
    m = X.shape[0]

    # Output layer gradients
    dz2 = a2 - y_oh                            # how wrong was each output neuron
    dW2 = (a1.T @ dz2) / m                     # gradient for W2
    db2 = np.mean(dz2, axis=0, keepdims=True)  # gradient for b2

    # Hidden layer gradients
    dz1 = (dz2 @ W2.T) * (z1 > 0)             # ReLU derivative: pass gradient only where z1 > 0
    dW1 = (X.T @ dz1) / m                      # gradient for W1
    db1 = np.mean(dz1, axis=0, keepdims=True)  # gradient for b1

    return dW1, db1, dW2, db2

def update(W1, b1, W2, b2, dW1, db1, dW2, db2, lr=0.1):
    W1 = W1 - lr * dW1
    b1 = b1 - lr * db1
    W2 = W2 - lr * dW2
    b2 = b2 - lr * db2
    return W1, b1, W2, b2

np.random.seed(0)

W1 = np.random.randn(784, 128) * np.sqrt(2 / 784)
b1 = np.zeros((1, 128))
W2 = np.random.randn(128, 10)  * np.sqrt(2 / 128)
b2 = np.zeros((1, 10))

# ─────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────
epochs     = 20
batch_size = 32
lr         = 0.1
m          = X_train.shape[0]  # 60000

for epoch in range(epochs):
    indices    = np.random.permutation(m)
    X_shuffled = X_train[indices]
    y_shuffled = y_train_oh[indices]

    epoch_loss  = 0
    num_batches = m // batch_size

    for i in range(num_batches):
        X_batch = X_shuffled[i * batch_size:(i + 1) * batch_size]
        y_batch = y_shuffled[i * batch_size:(i + 1) * batch_size]

        # Forward → loss → backward → update
        z1, a1, a2 = forward(X_batch, W1, b1, W2, b2)
        l           = loss(y_batch, a2)
        dW1, db1, dW2, db2 = backward(X_batch, y_batch, a1, a2, W2, z1)
        W1, b1, W2, b2     = update(W1, b1, W2, b2, dW1, db1, dW2, db2, lr)

        epoch_loss += l

    print(f"epoch {epoch+1:3d} | loss {epoch_loss / num_batches:.4f}")

# ─────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────
_, _, a2_test = forward(X_test, W1, b1, W2, b2)

# Pick the neuron with highest confidence as the prediction
predictions = np.argmax(a2_test, axis=1)

accuracy = np.mean(predictions == y_test)
print(f"\nTest accuracy: {accuracy * 100:.2f}%")

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
axes = axes.flatten()

for i in range(10):
    image  = X_test[i].reshape(28, 28)
    pred   = predictions[i]
    actual = y_test[i]
    color  = 'green' if pred == actual else 'red'

    axes[i].imshow(image, cmap='gray')
    axes[i].set_title(f"pred: {pred}  actual: {actual}", color=color)
    axes[i].axis('off')

plt.tight_layout()
plt.savefig('predictions.png')
print("Saved predictions.png")