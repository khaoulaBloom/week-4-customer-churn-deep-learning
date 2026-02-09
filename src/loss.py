import numpy as np

def binary_cross_entropy(y_true, y_pred):
    epsilon = 1e-8  # avoid log(0)
    return -np.mean(
        y_true * np.log(y_pred + epsilon) +
        (1 - y_true) * np.log(1 - y_pred + epsilon)
    )
