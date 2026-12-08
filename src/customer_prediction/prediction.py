import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from xgboost import XGBClassifier
from src.customer_prediction.preprocessing import (
    load_customer_data,
    create_features,
    prepare_revenue_data,
    prepare_churn_data,
    create_preprocessor,
)

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def train_revenue_models(data):
    X, y, numeric_features, categorical_features = prepare_revenue_data(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": TransformedTargetRegressor(
            regressor=LinearRegression(), func=np.log1p, inverse_func=np.expm1
        ),
        "Ridge": TransformedTargetRegressor(
            regressor=Ridge(), func=np.log1p, inverse_func=np.expm1
        ),
        "Lasso": TransformedTargetRegressor(
            regressor=Lasso(max_iter=100000), func=np.log1p, inverse_func=np.expm1
        ),
    }

    for name, model in models.items():
        preprocessor = create_preprocessor(numeric_features, categorical_features)
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

        if name == "Linear Regression":
            pipeline.fit(X_train, y_train)
            best_model = pipeline

        elif name == "Ridge":
            parameters = {"model__regressor__alpha": [0.1, 1, 10, 100, 500]}
            search = GridSearchCV(
                pipeline, parameters, cv=3, scoring="neg_mean_absolute_error", n_jobs=1
            )
            search.fit(X_train, y_train)
            best_model = search.best_estimator_
            print("Best parameters:", search.best_params_)

        else:
            parameters = {"model__regressor__alpha": [0.001, 0.01, 0.1, 1, 10, 100]}
            search = GridSearchCV(
                pipeline, parameters, cv=3, scoring="neg_mean_absolute_error", n_jobs=1
            )
            search.fit(X_train, y_train)
            best_model = search.best_estimator_
            print("Best parameters:", search.best_params_)

        file_name = name.lower().replace(" ", "_")
        joblib.dump(best_model, MODEL_DIR / f"revenue_{file_name}.pkl")
        print(name, "trained successfully")


def train_churn_models(data):
    X, y, numeric_features, categorical_features = prepare_churn_data(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    positive_count = (y_train == 1).sum()
    negative_count = (y_train == 0).sum()
    scale_weight = negative_count / positive_count

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced"
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced", random_state=42
        ),
        "XGBoost": XGBClassifier(
            random_state=42, eval_metric="logloss", scale_pos_weight=scale_weight
        ),
    }

    parameters = {
        "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10]},
        "Decision Tree": {
            "model__max_depth": [3, 5, 10, None],
            "model__min_samples_split": [2, 5, 10],
        },
        "Random Forest": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [5, 10, None],
            "model__min_samples_split": [2, 5, 10],
        },
        "XGBoost": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [3, 5, 7],
            "model__learning_rate": [0.01, 0.05, 0.1],
        },
    }

    for name, model in models.items():
        preprocessor = create_preprocessor(numeric_features, categorical_features)
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

        if name in ["Logistic Regression", "Decision Tree"]:
            search = GridSearchCV(
                pipeline, parameters[name], cv=cv, scoring="f1", n_jobs=1
            )
        else:
            search = RandomizedSearchCV(
                pipeline,
                parameters[name],
                n_iter=6,
                cv=cv,
                scoring="f1",
                random_state=42,
                n_jobs=1,
            )

        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        file_name = name.lower().replace(" ", "_")

        joblib.dump(best_model, MODEL_DIR / f"churn_{file_name}.pkl")

        print(name, "trained successfully")
        print("Best parameters:", search.best_params_)


if __name__ == "__main__":
    data = load_customer_data()
    data = create_features(data)

    print("Customer data loaded successfully")
    print("\nTraining revenue models")

    train_revenue_models(data)
    print("\nTraining churn models")

    train_churn_models(data)
    print("\nAll prediction models trained successfully")
