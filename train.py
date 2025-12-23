import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from model import get_model

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y)

model = get_model()
model.fit(X_train, y_train)

joblib.dump(model, "model.pkl")
print("Model trained and saved")
