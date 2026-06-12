import math
def sigmoid(x):
    return 1 / (1 + math.exp(-x))
def sigmoid_derivative(x):
    return x * (1 - x)
import pandas as pd
df = pd.read_csv('logic_gate_ann.csv')
inputs = df[['x1', 'x2']].values.tolist()
outputs = df['y'].tolist()
weights = [0.5, 0.5]
bias = 0.5
learning_rate = 0.1
for epoch in range(10000):
    for i in range(len(inputs)):
        x = inputs[i]
        target = outputs[i]
        net = x[0]*weights[0] + x[1]*weights[1] + bias
        out = sigmoid(net)
        error = target - out
        delta = error * sigmoid_derivative(out)
        weights[0] += learning_rate * delta * x[0]
        weights[1] += learning_rate * delta * x[1]
        bias += learning_rate * delta
print("Trained Weights:", weights)
print("Trained Bias:", bias)
for x in inputs:
    net = x[0]*weights[0] + x[1]*weights[1] + bias
    out = sigmoid(net)
    print(f"{x} -> {round(out)} (Actual: {out:.4f})")