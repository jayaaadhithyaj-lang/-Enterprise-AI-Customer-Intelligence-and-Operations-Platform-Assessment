import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"


def load_customer_data():
    customers = pd.read_csv(PROCESSED_DIR / "customers.csv")
    sales = pd.read_csv(PROCESSED_DIR / "sales.csv")

    sales["revenue"] = (
        sales["quantity"] * sales["unit_price"] * (1 - sales["discount_percent"] / 100)
    )

    customer_revenue = sales.groupby("customer_id")["revenue"].sum().reset_index()

    data = customers.merge(customer_revenue, on="customer_id", how="left")

    data["revenue"] = data["revenue"].fillna(0)
    return data


def create_features(data):
    data = data.copy()
    data["signup_date"] = pd.to_datetime(data["signup_date"], errors="coerce")
    data["renewal_date"] = pd.to_datetime(data["renewal_date"], errors="coerce")

    data["signup_year"] = data["signup_date"].dt.year
    data["signup_month"] = data["signup_date"].dt.month
    data["contract_length_days"] = (data["renewal_date"] - data["signup_date"]).dt.days
    data["health_activity_interaction"] = (
        data["health_score"] * data["monthly_active_users"]
    )

    data["log_monthly_active_users"] = np.log1p(
        data["monthly_active_users"].clip(lower=0)
    )

    data["log_annual_contract_value"] = np.log1p(
        data["annual_contract_value"].clip(lower=0)
    )
    return data


def prepare_churn_data(data):

    # Churned = 1 & Active and At Risk = 0
    y = (data["customer_status"] == "Churned").astype(int)
    numeric_features = [
        "annual_contract_value",
        "health_score",
        "monthly_active_users",
        "signup_year",
        "signup_month",
        "contract_length_days",
        "health_activity_interaction",
        "log_monthly_active_users",
        "log_annual_contract_value",
    ]

    categorical_features = [
        "industry",
        "region",
        "plan",
        "country",
        "consent_marketing",
    ]

    X = data[numeric_features + categorical_features]
    return X, y, numeric_features, categorical_features


def load_sales_data():
    sales = pd.read_csv(PROCESSED_DIR / "sales.csv")
    sales["transaction_date"] = pd.to_datetime(
        sales["transaction_date"], errors="coerce"
    )
    sales["quantity"] = pd.to_numeric(sales["quantity"], errors="coerce").fillna(0)
    sales["unit_price"] = pd.to_numeric(sales["unit_price"], errors="coerce").fillna(0)
    sales["discount_percent"] = pd.to_numeric(
        sales["discount_percent"], errors="coerce"
    ).fillna(0)

    sales["transaction_revenue"] = (
        sales["quantity"] * sales["unit_price"] * (1 - sales["discount_percent"] / 100)
    )
    return sales


def calculate_historical_features(sales):

    historical_sales = sales[
        (sales["transaction_date"] >= "2024-01-01")
        & (sales["transaction_date"] < "2025-01-01")
    ].copy()

    historical_features = (
        historical_sales.groupby("customer_id")
        .agg(
            history_revenue=("transaction_revenue", "sum"),
            history_transaction_count=("transaction_id", "count"),
            history_total_quantity=("quantity", "sum"),
            history_average_order_value=("transaction_revenue", "mean"),
            history_average_discount=("discount_percent", "mean"),
            history_unique_products=("product", "nunique"),
            history_unique_sales_reps=("sales_rep_id", "nunique"),
        )
        .reset_index()
    )

    stage_counts = pd.crosstab(
        historical_sales["customer_id"], historical_sales["sales_stage"]
    )

    stage_counts.columns = [
        "history_stage_" + str(column).strip().lower().replace(" ", "_") + "_count"
        for column in stage_counts.columns
    ]
    stage_counts = stage_counts.reset_index()

    payment_counts = pd.crosstab(
        historical_sales["customer_id"], historical_sales["payment_status"]
    )

    payment_counts.columns = [
        "history_payment_" + str(column).strip().lower().replace(" ", "_") + "_count"
        for column in payment_counts.columns
    ]

    payment_counts = payment_counts.reset_index()

    historical_features = historical_features.merge(
        stage_counts, on="customer_id", how="left"
    )

    historical_features = historical_features.merge(
        payment_counts, on="customer_id", how="left"
    )
    return historical_features


def calculate_target_revenue(sales):
    target_sales = sales[
        (sales["transaction_date"] >= "2025-01-01")
        & (sales["transaction_date"] < "2026-01-01")
    ].copy()

    target_revenue = (
        target_sales.groupby("customer_id")["transaction_revenue"].sum().reset_index()
    )

    target_revenue = target_revenue.rename(columns={"transaction_revenue": "revenue"})
    return target_revenue


def prepare_revenue_data(data):
    customers = data.drop(columns=["revenue"], errors="ignore").copy()

    cutoff_date = pd.Timestamp("2024-12-31")

    customers = customers[customers["signup_date"] <= cutoff_date].copy()

    sales = load_sales_data()

    historical_features = calculate_historical_features(sales)

    target_revenue = calculate_target_revenue(sales)

    revenue_data = customers.merge(historical_features, on="customer_id", how="left")

    revenue_data = revenue_data.merge(target_revenue, on="customer_id", how="left")

    history_columns = [
        column for column in historical_features.columns if column != "customer_id"
    ]

    revenue_data[history_columns] = revenue_data[history_columns].fillna(0)

    revenue_data["revenue"] = revenue_data["revenue"].fillna(0)

    revenue_data["customer_tenure_days"] = (
        cutoff_date - revenue_data["signup_date"]
    ).dt.days

    revenue_data["history_revenue_per_transaction"] = revenue_data[
        "history_revenue"
    ] / revenue_data["history_transaction_count"].replace(0, 1)

    revenue_data["log_history_revenue"] = np.log1p(revenue_data["history_revenue"])

    revenue_data["log_history_transaction_count"] = np.log1p(
        revenue_data["history_transaction_count"]
    )

    stage_features = [
        column
        for column in revenue_data.columns
        if column.startswith("history_stage_") and column.endswith("_count")
    ]

    payment_features = [
        column
        for column in revenue_data.columns
        if column.startswith("history_payment_") and column.endswith("_count")
    ]

    for column in stage_features:
        new_column = column.replace("_count", "_rate")

        revenue_data[new_column] = revenue_data[column] / revenue_data[
            "history_transaction_count"
        ].replace(0, 1)

    for column in payment_features:
        new_column = column.replace("_count", "_rate")

        revenue_data[new_column] = revenue_data[column] / revenue_data[
            "history_transaction_count"
        ].replace(0, 1)

    numeric_features = [
        "history_revenue",
        "history_transaction_count",
        "history_total_quantity",
        "history_average_order_value",
        "history_average_discount",
        "history_unique_products",
        "history_unique_sales_reps",
        "customer_tenure_days",
        "history_revenue_per_transaction",
        "log_history_revenue",
        "log_history_transaction_count",
    ]

    numeric_features = numeric_features + stage_features
    numeric_features = numeric_features + payment_features
    numeric_features = numeric_features + [
        column
        for column in revenue_data.columns
        if column.startswith("history_stage_") and column.endswith("_rate")
    ]
    numeric_features = numeric_features + [
        column
        for column in revenue_data.columns
        if column.startswith("history_payment_") and column.endswith("_rate")
    ]

    categorical_features = ["industry", "region", "plan", "country"]

    X = revenue_data[numeric_features + categorical_features]
    y = revenue_data["revenue"]

    print("\nRevenue prediction data prepared")
    print("Total customers:", len(revenue_data))
    print("Historical data: 2024")
    print("Revenue prediction target: 2025")
    print("Numerical features:", len(numeric_features))
    print("Categorical features:", len(categorical_features))
    print("Total features:", len(numeric_features) + len(categorical_features))
    return X, y, numeric_features, categorical_features


def create_preprocessor(numeric_features, categorical_features):
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )
    return preprocessor


if __name__ == "__main__":
    data = load_customer_data()
    data = create_features(data)

    print("Customer data loaded successfully")
    print("Total customer records:", len(data))
    print("\nChurn status:")
    print(data["customer_status"].value_counts())
    print("\nPreparing revenue prediction data")
    X, y, numeric_features, categorical_features = prepare_revenue_data(data)

    print("\nRevenue feature records:", len(X))
    print("Numerical features:", len(numeric_features))
    print("Categorical features:", len(categorical_features))
