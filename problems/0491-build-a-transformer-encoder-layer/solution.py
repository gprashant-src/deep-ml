import numpy as np

def relu(x):
    return np.maximum(0, x)


def ffn(x, w1, b1, w2, b2):
    y = relu(x @ w1 + b1)
    return y @ w2 + b2

def transformer_encoder_layer(X: np.ndarray, weights: dict, num_heads: int, eps: float = 1e-5) -> np.ndarray:
    """
    Forward pass of a single Transformer Encoder Layer.

    Args:
        X: Input tensor of shape (batch_size, seq_len, d_model)
        weights: Dictionary containing all weight matrices and normalization parameters
        num_heads: Number of attention heads
        eps: Epsilon for layer normalization

    Returns:
        Output tensor of shape (batch_size, seq_len, d_model)
    """
    # Your code here
    B, S, D = X.shape
    H = num_heads
    d = D // H

    q = X @ weights['W_q']
    k = X @ weights['W_k']
    v = X @ weights['W_v']

    q = q.reshape(B, S, H, d).transpose(0, 2, 1, 3)
    k = k.reshape(B, S, H, d).transpose(0, 2, 1, 3)
    v = v.reshape(B, S, H, d).transpose(0, 2, 1, 3)

    a = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(d)

    a = a - np.max(a, axis=-1, keepdims=True)
    a = np.exp(a)
    a = a / np.sum(a, axis=-1, keepdims=True)

    y = a @ v
    y = y.transpose(0, 2, 1, 3).reshape(B, S, D)

    y = y @ weights['W_o']
    x1 = X + y

    m = np.mean(x1, axis=-1, keepdims=True)
    v = np.var(x1, axis=-1, keepdims=True)
    x1 = (x1 - m) / np.sqrt(v + eps)
    x1 = x1 * weights['gamma1'] + weights['beta1']

    y = ffn(x1, weights['W1'], weights['b1'], weights['W2'], weights['b2'])

    x2 = x1 + y

    m = np.mean(x2, axis=-1, keepdims=True)
    v = np.var(x2, axis=-1, keepdims=True)
    x2 = (x2 - m) / np.sqrt(v + eps)
    x2 = x2 * weights['gamma2'] + weights['beta2']

    return x2