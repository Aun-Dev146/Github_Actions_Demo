import joblib
from sklearn.datasets import load_iris

model = joblib.load("model.pkl")
X, y = load_iris(return_X_y=True)

accuracy = model.score(X, y)
print("Accuracy:", accuracy)

assert accuracy > 0.8
