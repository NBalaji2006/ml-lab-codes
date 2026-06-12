import pandas as pd
import math
import matplotlib.pyplot as plt
import numpy as np
df = pd.read_csv('logisticreg.csv')
X = df.iloc[:, 0].values.tolist()
Y = df.iloc[:, 1].values.tolist()
w = 0
b = 0
learning_rate = 0.001
epochs = 1000
def sigmoid(z):
    return 1 / (1 + math.exp(-z))
for epoch in range(epochs):
    for i in range(len(X)):
        x = X[i]
        z = (w * x) + b
        y_pred = sigmoid(z)
        error = y_pred - Y[i]
        w = w - learning_rate * error * x
        b = b - learning_rate * error
print("Weight =", w)
print("Bias =", b)
print("\nPredictions:\n")
predictions = []
for i in range(len(X)):
    z = (w * X[i]) + b
    y_pred = sigmoid(z)
    predictions.append(y_pred)
    if y_pred >= 0.5:
        print(X[i], "-> 1")
    else:
        print(X[i], "-> 0")
# ---------------- GRAPH ----------------
# Scatter plot of actual data
plt.scatter(X, Y, label="Actual Data")
x_line = np.linspace(min(X), max(X), 100)
y_line = []
for x in x_line:
    z = (w * x) + b
    y_line.append(sigmoid(z))
plt.plot(x_line, y_line, label="Sigmoid Curve")
plt.xlabel("X")
plt.ylabel("Probability")
plt.title("Logistic Regression")
plt.legend()
plt.grid(True)
