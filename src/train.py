from data.churn_data import load_churn_data
from src.model import NeuralNetwork
from src.loss import binary_cross_entropy

X, y = load_churn_data()

model = NeuralNetwork()

epochs = 1000
learning_rate = 0.1

for epoch in range(epochs):
    y_pred = model.forward(X)
    loss = binary_cross_entropy(y, y_pred)
    model.backward(X, y, learning_rate)

    if epoch % 100 == 0:
        print(f"Epoch {epoch} | Loss: {loss:.4f}")


print("Predictions:", model.forward(X).round(2))
print("True labels:", y)
