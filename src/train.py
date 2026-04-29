import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from preprocess import load_data
import joblib
import os

# FIX MLflow tracking
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("iris-classification")

X_train, X_test, y_train, y_test = load_data()

models = [
    RandomForestClassifier(n_estimators=50),
    RandomForestClassifier(n_estimators=100),
    SVC()
]

best_model = None
best_acc = 0

for i, model in enumerate(models):

    with mlflow.start_run():

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)

        mlflow.log_param("model_type", type(model).__name__)
        mlflow.log_metric("accuracy", acc)

        mlflow.sklearn.log_model(model, "model")

        print(f"Run {i+1} Accuracy: {acc}")

        if acc > best_acc:
            best_acc = acc
            best_model = model

# Save best model
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/best_model.pkl")

print("Best Accuracy:", best_acc)