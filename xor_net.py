import numpy as np

# XOR truth table
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([[0], [1], [1], [0]])

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def forward(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)
    return a1, a2

def loss(y, a2):
    return -np.mean(y * np.log(a2) + (1 - y) * np.log(1 - a2))

def backward(X, y, a1, a2, W2):
    m = y.shape[0]
    dz2 = a2 - y
    dW2 = (a1.T @ dz2) / m
    db2 = np.mean(dz2, axis=0, keepdims=True)
    dz1 = (dz2 @ W2.T) * (a1 * (1 - a1))
    dW1 = (X.T @ dz1) / m
    db1 = np.mean(dz1, axis=0, keepdims=True)
    return dW1, db1, dW2, db2

def update(W1, b1, W2, b2, dW1, db1, dW2, db2, lr=0.1):
    W1 = W1 - lr * dW1
    b1 = b1 - lr * db1
    W2 = W2 - lr * dW2
    b2 = b2 - lr * db2
    return W1, b1, W2, b2

# Initialize
np.random.seed(0)
W1 = np.random.randn(2, 4)
b1 = np.zeros((1, 4))
W2 = np.random.randn(4, 1)
b2 = np.zeros((1, 1))

# Training loop
for epoch in range(200000):
    a1, a2 = forward(X, W1, b1, W2, b2)
    l = loss(y, a2)
    dW1, db1, dW2, db2 = backward(X, y, a1, a2, W2)
    W1, b1, W2, b2 = update(W1, b1, W2, b2, dW1, db1, dW2, db2, lr=1.0)

    if epoch % 10000 == 0:
        print(f"epoch {epoch:5d} | loss {l:.6f}")
        
print("\nPredictions:")
_, a2 = forward(X, W1, b1, W2, b2)
for i in range(len(X)):
    print(f"  {X[i]} → predicted: {a2[i][0]:.4f}  target: {y[i][0]}")