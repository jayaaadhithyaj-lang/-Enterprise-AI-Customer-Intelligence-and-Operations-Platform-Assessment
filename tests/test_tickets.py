import pandas as pd
import pytest
import torch
import joblib
from pathlib import Path
import src.ticket_intelligence.classification as classification
from src.ticket_intelligence.classification import TicketClassifier


@pytest.fixture
def sample_data():
    data = []

    for i in range(40):
        if i % 2 == 0:
            category = "Billing"
            priority = "P1"
            sentiment = "Negative"
            intent = "billing_question"
            text = "invoice payment problem"
        else:
            category = "Account Access"
            priority = "P3"
            sentiment = "Positive"
            intent = "account_access_issue"
            text = "workspace login access"
        data.append(
            {
                "ticket_text": text,
                "category": category,
                "priority": priority,
                "customer_sentiment": sentiment,
                "intent": intent,
            }
        )

    return pd.DataFrame(data)


@pytest.fixture
def classifier(tmp_path, monkeypatch):
    monkeypatch.setattr(classification, "MODEL_DIR", tmp_path)

    return TicketClassifier()


def test_load_ticket_data(classifier, sample_data, tmp_path, monkeypatch):
    data_file = tmp_path / "ticket_training_data.csv"
    sample_data.to_csv(data_file, index=False)
    monkeypatch.setattr(classification, "DATA_FILE", data_file)

    data = classifier.load_data()
    assert len(data) == 40
    assert "ticket_text" in data.columns
    assert "category" in data.columns
    assert "priority" in data.columns
    assert "customer_sentiment" in data.columns
    assert "intent" in data.columns


def test_train_ticket_model(classifier, sample_data):
    model = classifier.train_model(sample_data, "category")
    assert model is not None

    model_file = classification.MODEL_DIR / "ticket_category_model.pkl"
    assert model_file.exists()

    saved_model = joblib.load(model_file)
    assert saved_model is not None


def test_predict_ticket(classifier, sample_data):
    target_columns = ["category", "priority", "customer_sentiment", "intent"]

    for target in target_columns:
        classifier.train_model(sample_data, target)
    predictions = classifier.predict_ticket("invoice payment problem")

    assert len(predictions) == 4
    assert "category" in predictions
    assert "priority" in predictions
    assert "customer_sentiment" in predictions
    assert "intent" in predictions


def test_extract_entities(classifier):
    text = (
        "I am John Smith. "
        "I reported an issue on 12/05/2026. "
        "The incorrect charge was ₹5,000."
    )
    entities = classifier.extract_entities(text)

    assert "dates" in entities
    assert "monetary_amounts" in entities
    assert "names" in entities
    assert "12/05/2026" in entities["dates"]
    assert "₹5,000" in entities["monetary_amounts"]

    if classification.nlp is not None:
        assert "John Smith" in entities["names"]


def test_word2vec_exploration(classifier, sample_data):

    classifier.explore_word2vec(sample_data)

    model_file = classification.MODEL_DIR / "ticket_word2vec_pytorch.pth"
    assert model_file.exists()

    saved_model = torch.load(model_file, map_location="cpu", weights_only=False)
    assert "model_state_dict" in saved_model
    assert "vocabulary" in saved_model
    assert "embedding_size" in saved_model
    assert saved_model["embedding_size"] == 50
