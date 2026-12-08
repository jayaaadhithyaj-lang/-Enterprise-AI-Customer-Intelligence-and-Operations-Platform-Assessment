import pandas as pd
from src.customer_prediction import preprocessing
from src.customer_prediction import segmentation


def test_customer_data():
    data = preprocessing.load_customer_data()
    data = preprocessing.create_features(data)

    assert len(data) > 0
    assert "signup_year" in data.columns
    assert "log_annual_contract_value" in data.columns


def test_churn_data():
    data = preprocessing.load_customer_data()
    data = preprocessing.create_features(data)

    X, y, numeric_features, categorical_features = preprocessing.prepare_churn_data(
        data
    )
    assert len(X) == len(y)
    assert len(numeric_features) > 0
    assert len(categorical_features) > 0


def test_revenue_data():
    data = preprocessing.load_customer_data()
    data["signup_date"] = pd.to_datetime(data["signup_date"], errors="coerce")

    X, y, numeric_features, categorical_features = preprocessing.prepare_revenue_data(
        data
    )

    assert len(X) == len(y)
    assert "revenue" not in X.columns
    assert len(numeric_features) > 0
    assert len(categorical_features) > 0


def test_preprocessing():
    data = preprocessing.load_customer_data()
    data = preprocessing.create_features(data)

    X, y, numeric_features, categorical_features = preprocessing.prepare_churn_data(
        data
    )
    preprocessor = preprocessing.create_preprocessor(
        numeric_features, categorical_features
    )
    transformed_data = preprocessor.fit_transform(X)
    assert transformed_data.shape[0] == len(X)


def test_customer_segmentation(tmp_path, monkeypatch):
    data = preprocessing.load_customer_data()
    features = segmentation.prepare_data(data)

    monkeypatch.setattr(segmentation, "CHARTS_FOLDER", tmp_path)
    monkeypatch.setattr(segmentation, "PROCESSED_FOLDER", tmp_path)

    best_k = segmentation.find_optimal_clusters(features)
    result = segmentation.perform_segmentation(data, features, best_k)

    assert "customer_segment" in result.columns
    assert len(result) == len(data)
    assert (tmp_path / "customer_elbow_method.png").exists()
    assert (tmp_path / "customer_silhouette_score.png").exists()
    assert (tmp_path / "customer_segments.csv").exists()
