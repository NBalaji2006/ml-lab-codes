import pandas as pd
from sklearn.ensemble import RandomForestClassifier
df = pd.read_csv('randomforest.csv')
X = df.iloc[:, :-1]
Y = df.iloc[:, -1]
model = RandomForestClassifier(n_estimators=10)
model.fit(X, Y)
predictions = model.predict(X)
print("Predictions:\n")
actual = Y.tolist()
for i in range(len(predictions)):
    print(f"Actual: {actual[i]}, Predicted: {predictions[i]}")