import numpy as np

def load_churn_data():
   

    X = np.array([
        [40, 0, 24, 20],
        [5, 3, 2, 15],
        [30, 1, 18, 25],
        [2, 4, 1, 10],
        [25, 0, 12, 22],
        [1, 5, 1, 8]
    ])

    y = np.array([[0], [1], [0], [1], [0], [1]])

    # normalize features
    X = X / X.max(axis=0)

    return X, y
