import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

def test_model_accuracy():
    model = joblib.load("models/best_model.pkl")

    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    acc = model.score(X_test, y_test)

    assert acc > 0.7