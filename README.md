🔹 Project Overview

This project implements an end-to-end MLOps pipeline using MLflow and GitHub Actions for automation. The Iris dataset is used for classification.

🔹 Model Development

Three models were trained:

Random Forest (50 trees)
Random Forest (100 trees)
Support Vector Machine

Evaluation metric: Accuracy

Best model selected based on highest accuracy.

🔹 MLflow Tracking
Parameters logged: model type, n_estimators
Metrics logged: accuracy
Models logged using MLflow
Multiple runs compared in MLflow UI
🔹 Model Registry

Best model registered and assigned stages:

Staging
Production
🔹 CI/CD Pipeline

GitHub Actions automates:

Training
Testing
Retraining

Pipeline triggers:

Push to main
Weekly cron job
🔹 Testing

Pytest ensures model accuracy > 0.7
If test fails → pipeline fails

🔹 Auto Retraining

Time-based retraining implemented:

Weekly retraining
New model compared with old
Replaced only if better
🔹 Deployment

Best model saved as:

models/best_model.pkl

Deployed to Hugging Face Hub.

🔹 Conclusion

The pipeline ensures continuous training, evaluation, and deployment of ML models with automation and monitoring.