import pandas as pd
import re
import joblib
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

try:
    import spacy

    nlp = spacy.load("en_core_web_sm")
except Exception:
    nlp = None


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = BASE_DIR / "data" / "processed" / "ticket_training_data.csv"

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


class TicketClassifier:

    def load_data(self):
        print("Loading prepared ticket data")
        data = pd.read_csv(DATA_FILE)

        print("Total tickets:", len(data))
        return data

    def train_model(self, data, target_column):
        print("\nTraining model for:", target_column)
        X = data["ticket_text"]
        y = data[target_column]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        model = Pipeline(
            [
                ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
                ("classifier", LogisticRegression(max_iter=1000)),
            ]
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        print("Accuracy:", round(accuracy, 4))
        print("\nClassification Report:")
        print(classification_report(y_test, predictions, zero_division=0))

        model_file = MODEL_DIR / f"ticket_{target_column}_model.pkl"
        joblib.dump(model, model_file)

        print("Model saved:", model_file)
        return model

    def explore_word2vec(self, data):
        print("\nStarting Word2Vec exploration using PyTorch")
        torch.manual_seed(42)

        sentences = []

        for text in data["ticket_text"].dropna():
            words = re.findall(r"\b[a-z]+\b", text.lower())
            if len(words) > 1:
                sentences.append(words)

        vocabulary = sorted(set(word for sentence in sentences for word in sentence))
        word_to_index = {word: index for index, word in enumerate(vocabulary)}
        index_to_word = {index: word for word, index in word_to_index.items()}

        print("Vocabulary size:", len(vocabulary))
        if len(vocabulary) < 2:
            print("Not enough words for Word2Vec training")
            return

        training_pairs = []
        window_size = 2
        for sentence in sentences:
            for index, word in enumerate(sentence):
                start = max(0, index - window_size)
                end = min(len(sentence), index + window_size + 1)
                for context_index in range(start, end):
                    if context_index != index:
                        center_word = word_to_index[word]
                        context_word = word_to_index[sentence[context_index]]
                        training_pairs.append((center_word, context_word))

        if len(training_pairs) == 0:
            print("No training pairs were created")
            return
        print("Training pairs:", len(training_pairs))

        inputs = torch.tensor([pair[0] for pair in training_pairs], dtype=torch.long)
        targets = torch.tensor([pair[1] for pair in training_pairs], dtype=torch.long)
        dataset = TensorDataset(inputs, targets)
        loader = DataLoader(dataset, batch_size=64, shuffle=True)

        class Word2VecModel(nn.Module):

            def __init__(self, vocabulary_size, embedding_size):
                super().__init__()
                self.input_embeddings = nn.Embedding(vocabulary_size, embedding_size)
                self.output_embeddings = nn.Embedding(vocabulary_size, embedding_size)

            def forward(self, words):
                word_vectors = self.input_embeddings(words)
                scores = torch.matmul(word_vectors, self.output_embeddings.weight.T)
                return scores

        embedding_size = 50
        model = Word2VecModel(len(vocabulary), embedding_size)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()

        print("\nTraining Word2Vec Skip-gram model")

        epochs = 20

        for epoch in range(epochs):
            total_loss = 0
            model.train()

            for center_words, context_words in loader:
                optimizer.zero_grad()
                predictions = model(center_words)
                loss = criterion(predictions, context_words)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            average_loss = total_loss / len(loader)
            print("Epoch:", epoch + 1, "Training Loss:", round(average_loss, 4))

        print("\nWord2Vec Similarity Results")

        model.eval()

        embeddings = model.input_embeddings.weight.detach()
        normalized_embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        sample_words = ["invoice", "dashboard", "integration"]

        for word in sample_words:
            if word in word_to_index:
                word_index = word_to_index[word]
                similarities = torch.matmul(
                    normalized_embeddings, normalized_embeddings[word_index]
                )
                top_indices = torch.topk(
                    similarities, k=min(4, len(vocabulary))
                ).indices

                print("\nSimilar words for:", word)

                for index in top_indices:
                    similar_word = index_to_word[index.item()]

                    if similar_word != word:
                        print(similar_word, round(similarities[index].item(), 4))

        model_file = MODEL_DIR / "ticket_word2vec_pytorch.pth"

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "vocabulary": word_to_index,
                "embedding_size": embedding_size,
            },
            model_file,
        )
        print("\nWord2Vec model saved:", model_file)

    def train_all_models(self):
        data = self.load_data()
        target_columns = ["category", "priority", "customer_sentiment", "intent"]
        trained_models = {}

        for target in target_columns:
            model = self.train_model(data, target)
            trained_models[target] = model
        print("\nAll ticket classification models trained")

        self.explore_word2vec(data)
        return trained_models

    def predict_ticket(self, ticket_text):
        print("\nPredicting ticket details")

        target_columns = ["category", "priority", "customer_sentiment", "intent"]
        predictions = {}

        for target in target_columns:
            model_file = MODEL_DIR / f"ticket_{target}_model.pkl"
            model = joblib.load(model_file)
            prediction = model.predict([ticket_text])[0]
            predictions[target] = prediction
        return predictions

    def extract_entities(self, ticket_text):
        print("\nExtracting named entities")

        entities = {"names": [], "dates": [], "monetary_amounts": []}

        if nlp is not None:
            doc = nlp(ticket_text)
            for entity in doc.ents:
                if entity.label_ == "PERSON":
                    entities["names"].append(entity.text)

        else:
            print("spaCy model not installed. Name extraction skipped.")

        date_pattern = r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b" r"|\b\d{4}-\d{2}-\d{2}\b"
        entities["dates"] = re.findall(date_pattern, ticket_text)

        money_pattern = (
            r"(?:₹|\$|€|£)\s?\d+(?:,\d{3})*(?:\.\d{1,2})?"
            r"|\b\d+(?:,\d{3})*(?:\.\d{1,2})?\s?"
            r"(?:INR|USD|EUR|GBP)\b"
        )

        entities["monetary_amounts"] = re.findall(
            money_pattern, ticket_text, re.IGNORECASE
        )
        return entities


if __name__ == "__main__":
    classifier = TicketClassifier()
    classifier.train_all_models()
    sample_text = (
        "I am John Smith. I reported a billing issue on 12/05/2026. "
        "The incorrect charge was ₹5,000."
    )
    predictions = classifier.predict_ticket(sample_text)

    print("\nSample Ticket Predictions:")
    print(predictions)

    entities = classifier.extract_entities(sample_text)

    print("\nExtracted Entities:")
    print(entities)
