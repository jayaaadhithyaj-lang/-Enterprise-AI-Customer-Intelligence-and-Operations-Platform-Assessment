import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import time
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = BASE_DIR / "data" / "processed" / "ticket_training_data.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "distilbert-base-uncased"

TARGET_COLUMNS = ["category", "priority", "customer_sentiment", "intent"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.set_num_threads(2)


class TicketTextDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=32,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        input_ids = self.encodings["input_ids"][index]
        attention_mask = self.encodings["attention_mask"][index]
        labels = self.labels[index]
        return input_ids, attention_mask, labels


class DistilBERTTicketModel(nn.Module):

    def __init__(self, number_of_classes):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL_NAME)
        hidden_size = self.bert.config.hidden_size

        for parameter in self.bert.parameters():
            parameter.requires_grad = False

        for layer in self.bert.transformer.layer[-2:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

        self.dropout = nn.Dropout(0.2)
        self.classifiers = nn.ModuleDict(
            {
                target: nn.Linear(hidden_size, number_of_classes[target])
                for target in TARGET_COLUMNS
            }
        )

    def forward(self, input_ids, attention_mask):
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        text_features = output.last_hidden_state[:, 0, :]
        text_features = self.dropout(text_features)
        predictions = {}

        for target in TARGET_COLUMNS:
            predictions[target] = self.classifiers[target](text_features)
        return predictions


class TicketFeatureDataset(Dataset):

    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


class TicketNeuralNetwork(nn.Module):

    def __init__(self, input_size, number_of_classes):
        super().__init__()
        self.shared_layers = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.classifiers = nn.ModuleDict(
            {
                target: nn.Linear(64, number_of_classes[target])
                for target in TARGET_COLUMNS
            }
        )

    def forward(self, features):
        hidden = self.shared_layers(features)
        predictions = {}
        for target in TARGET_COLUMNS:
            predictions[target] = self.classifiers[target](hidden)
        return predictions


class TicketModelTrainer:

    def __init__(self):
        print("Using device:", DEVICE)

        self.data = None
        self.label_encoders = {}
        self.number_of_classes = {}
        self.train_indices = None
        self.test_indices = None

    def load_data(self):
        print("\nLoading ticket training data")

        self.data = pd.read_csv(DATA_FILE)
        self.data = self.data.dropna(
            subset=["ticket_text"] + TARGET_COLUMNS
        ).reset_index(drop=True)
        print("Total tickets:", len(self.data))

        for target in TARGET_COLUMNS:
            encoder = LabelEncoder()
            self.data[target + "_encoded"] = encoder.fit_transform(self.data[target])
            self.label_encoders[target] = encoder
            self.number_of_classes[target] = len(encoder.classes_)

        indices = np.arange(len(self.data))

        self.train_indices, self.test_indices = train_test_split(
            indices, test_size=0.2, random_state=42, stratify=self.data["category"]
        )

        print("Training records:", len(self.train_indices))
        print("Testing records:", len(self.test_indices))

    def get_labels(self, indices):
        labels = self.data.iloc[indices][
            [target + "_encoded" for target in TARGET_COLUMNS]
        ].values
        return labels

    def print_results(self, actual, predicted, model_name):
        print("\n" + model_name + " Evaluation")

        for index, target in enumerate(TARGET_COLUMNS):
            encoder = self.label_encoders[target]
            actual_labels = encoder.inverse_transform(actual[:, index])
            predicted_labels = encoder.inverse_transform(predicted[target])
            accuracy = accuracy_score(actual_labels, predicted_labels)

            print("\nTarget:", target)
            print("Accuracy:", round(accuracy, 4))
            print("\nClassification Report:")
            print(
                classification_report(actual_labels, predicted_labels, zero_division=0)
            )

    def train_distilbert(self):
        print("\nStarting DistilBERT training")

        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        train_texts = self.data.iloc[self.train_indices]["ticket_text"].tolist()
        test_texts = self.data.iloc[self.test_indices]["ticket_text"].tolist()
        train_labels = self.get_labels(self.train_indices)
        test_labels = self.get_labels(self.test_indices)

        print("Preparing ticket text for DistilBERT")

        train_dataset = TicketTextDataset(train_texts, train_labels, tokenizer)
        test_dataset = TicketTextDataset(test_texts, test_labels, tokenizer)
        train_loader = DataLoader(
            train_dataset, batch_size=8, shuffle=True, num_workers=0
        )
        test_loader = DataLoader(
            test_dataset, batch_size=8, shuffle=False, num_workers=0
        )

        model = DistilBERTTicketModel(self.number_of_classes)
        model.to(DEVICE)

        optimizer = torch.optim.AdamW(
            filter(lambda parameter: parameter.requires_grad, model.parameters()),
            lr=2e-5,
        )

        criterion = nn.CrossEntropyLoss()
        epochs = 1

        for epoch in range(epochs):
            model.train()
            total_loss = 0
            start_time = time.time()
            print("\nDistilBERT Epoch:", epoch + 1)

            for batch_number, batch in enumerate(train_loader):
                input_ids, attention_mask, labels = batch
                input_ids = input_ids.to(DEVICE)
                attention_mask = attention_mask.to(DEVICE)
                labels = labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(input_ids, attention_mask)

                loss = 0

                for index, target in enumerate(TARGET_COLUMNS):
                    target_loss = criterion(outputs[target], labels[:, index])
                    loss += target_loss

                loss.backward()
                optimizer.step()
                total_loss += loss.item()

                if (batch_number + 1) % 20 == 0:
                    print(
                        "Completed batches:", batch_number + 1, "/", len(train_loader)
                    )

            average_loss = total_loss / len(train_loader)

            print("Training Loss:", round(average_loss, 4))
            print("Epoch time:", round(time.time() - start_time, 2), "seconds")

        print("\nEvaluating DistilBERT")
        model.eval()
        predictions = {target: [] for target in TARGET_COLUMNS}

        with torch.no_grad():

            for batch in test_loader:
                input_ids, attention_mask, labels = batch
                input_ids = input_ids.to(DEVICE)
                attention_mask = attention_mask.to(DEVICE)
                outputs = model(input_ids, attention_mask)

                for target in TARGET_COLUMNS:
                    predicted = torch.argmax(outputs[target], dim=1)
                    predictions[target].extend(predicted.cpu().numpy())

        predictions = {
            target: np.array(predictions[target]) for target in TARGET_COLUMNS
        }

        self.print_results(test_labels, predictions, "DistilBERT")
        model_path = MODEL_DIR / "distilbert_ticket_model.pth"
        torch.save(model.state_dict(), model_path)
        tokenizer.save_pretrained(MODEL_DIR / "distilbert_tokenizer")

        print("\nDistilBERT model saved:", model_path)
        return model

    def train_neural_network(self):
        print("\nStarting custom PyTorch Neural Network")

        train_texts = self.data.iloc[self.train_indices]["ticket_text"]
        test_texts = self.data.iloc[self.test_indices]["ticket_text"]
        vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))

        print("Preparing TF-IDF features")

        X_train = vectorizer.fit_transform(train_texts).toarray().astype(np.float32)
        X_test = vectorizer.transform(test_texts).toarray().astype(np.float32)
        y_train = self.get_labels(self.train_indices)
        y_test = self.get_labels(self.test_indices)

        train_dataset = TicketFeatureDataset(X_train, y_train)
        test_dataset = TicketFeatureDataset(X_test, y_test)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        model = TicketNeuralNetwork(X_train.shape[1], self.number_of_classes)
        model.to(DEVICE)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        epochs = 10

        for epoch in range(epochs):
            model.train()
            total_loss = 0

            for features, labels in train_loader:
                features = features.to(DEVICE)
                labels = labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(features)

                loss = 0

                for index, target in enumerate(TARGET_COLUMNS):
                    target_loss = criterion(outputs[target], labels[:, index])
                    loss += target_loss
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            average_loss = total_loss / len(train_loader)

            print(
                "Neural Network Epoch:",
                epoch + 1,
                "Training Loss:",
                round(average_loss, 4),
            )

        print("\nEvaluating custom neural network")

        model.eval()

        predictions = {target: [] for target in TARGET_COLUMNS}

        with torch.no_grad():
            for features, labels in test_loader:
                features = features.to(DEVICE)
                outputs = model(features)

                for target in TARGET_COLUMNS:
                    predicted = torch.argmax(outputs[target], dim=1)
                    predictions[target].extend(predicted.cpu().numpy())

        predictions = {
            target: np.array(predictions[target]) for target in TARGET_COLUMNS
        }

        self.print_results(y_test, predictions, "Custom PyTorch Neural Network")
        model_path = MODEL_DIR / "ticket_neural_network.pth"

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_size": X_train.shape[1],
                "number_of_classes": self.number_of_classes,
            },
            model_path,
        )

        vectorizer_path = MODEL_DIR / "ticket_neural_network_vectorizer.pkl"
        joblib.dump(vectorizer, vectorizer_path)

        print("\nNeural Network model saved:", model_path)
        print("Vectorizer saved:", vectorizer_path)
        return model

    def save_label_encoders(self):
        encoder_path = MODEL_DIR / "ticket_label_encoders.pkl"
        joblib.dump(self.label_encoders, encoder_path)
        print("\nLabel encoders saved:", encoder_path)

    def train_all_models(self):
        self.load_data()
        self.train_distilbert()
        self.train_neural_network()
        self.save_label_encoders()

        print("\nAll ticket models trained successfully")


if __name__ == "__main__":

    trainer = TicketModelTrainer()
    trainer.train_all_models()
