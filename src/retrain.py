import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from preprocess import load_data
import mlflow.sklearn

mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("iris-retraining")

X_train, X_test, y_train, y_test = load_data()

model = RandomForestClassifier(n_estimators=100)

with mlflow.start_run():

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)

    mlflow.log_metric("accuracy", acc)
    mlflow.log_param("model", "RandomForest")

    mlflow.sklearn.log_model(model, "model")

    print("Retrain Accuracy:", acc)