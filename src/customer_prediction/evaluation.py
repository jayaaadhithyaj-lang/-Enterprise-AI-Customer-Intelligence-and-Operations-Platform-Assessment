import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from src.customer_prediction.preprocessing import *

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR = BASE_DIR / "outputs" / "evaluation_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_revenue_models(data):
    X, y, numeric_features, categorical_features = prepare_revenue_data(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model_names = ["Linear Regression", "Ridge", "Lasso"]
    results = []
    print("\nRevenue Model Evaluation")

    baseline_predictions = np.full(len(y_test), y_train.mean())
    baseline_mae = mean_absolute_error(y_test, baseline_predictions)
    baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_predictions))
    baseline_r2 = r2_score(y_test, baseline_predictions)

    print("\nMean Prediction Baseline")
    print("MAE:", round(baseline_mae, 2))
    print("RMSE:", round(baseline_rmse, 2))
    print("R2 Score:", round(baseline_r2, 4))

    results.append(
        {
            "Task": "Revenue",
            "Model": "Mean Baseline",
            "MAE": baseline_mae,
            "RMSE": baseline_rmse,
            "R2": baseline_r2,
        }
    )

    for name in model_names:
        file_name = name.lower().replace(" ", "_")

        model = joblib.load(MODEL_DIR / f"revenue_{file_name}.pkl")
        predictions = model.predict(X_test)

        predictions = np.maximum(predictions, 0)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)
        results.append(
            {"Task": "Revenue", "Model": name, "MAE": mae, "RMSE": rmse, "R2": r2}
        )

        print("\nModel:", name)
        print("MAE:", round(mae, 2))
        print("RMSE:", round(rmse, 2))
        print("R2 Score:", round(r2, 4))
    return results


def evaluate_churn_models(data):
    X, y, numeric_features, categorical_features = prepare_churn_data(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model_names = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]
    results = []
    print("\nChurn Model Evaluation")

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for name in model_names:
        file_name = name.lower().replace(" ", "_")
        model = joblib.load(MODEL_DIR / f"churn_{file_name}.pkl")

        training_probabilities = cross_val_predict(
            clone(model), X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]

        thresholds = np.arange(0.10, 0.91, 0.05)
        best_threshold = 0.5
        best_f1 = 0

        for threshold in thresholds:
            training_predictions = (training_probabilities >= threshold).astype(int)
            current_f1 = f1_score(y_train, training_predictions, zero_division=0)

            if current_f1 > best_f1:
                best_f1 = current_f1
                best_threshold = threshold

        test_probabilities = model.predict_proba(X_test)[:, 1]
        predictions = (test_probabilities >= best_threshold).astype(int)

        f1 = f1_score(y_test, predictions, zero_division=0)
        precision = precision_score(y_test, predictions, zero_division=0)

        recall = recall_score(y_test, predictions, zero_division=0)
        roc_auc = roc_auc_score(y_test, test_probabilities)

        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

        results.append(
            {
                "Task": "Churn",
                "Model": name,
                "F1 Score": f1,
                "Precision": precision,
                "Recall": recall,
                "ROC-AUC": roc_auc,
                "Threshold": best_threshold,
            }
        )

        print("\nModel:", name)
        print("Selected Threshold:", best_threshold)
        print("F1 Score:", round(f1, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("ROC-AUC:", round(roc_auc, 4))

        print("Confusion Matrix:")
        print(matrix)

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix, display_labels=["Not Churned", "Churned"]
        )
        display.plot()

        plt.title(name + " Confusion Matrix")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{file_name}_confusion_matrix.png")
        plt.close()
    return results


def save_evaluation_results(revenue_results, churn_results):
    all_results = revenue_results + churn_results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(OUTPUT_DIR / "model_evaluation.csv", index=False)

    print("\nEvaluation results saved successfully")
    print("\nFinal Model Comparison")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    data = load_customer_data()
    data = create_features(data)

    print("Customer data loaded for evaluation")
    revenue_results = evaluate_revenue_models(data)
    churn_results = evaluate_churn_models(data)

    save_evaluation_results(revenue_results, churn_results)
    print("\nModel evaluation completed successfully")
