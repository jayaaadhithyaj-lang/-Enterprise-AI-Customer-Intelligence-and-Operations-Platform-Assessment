import os
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from src.customer_prediction.preprocessing import load_customer_data

BASE_DIR = Path(__file__).resolve().parents[2]

CHARTS_FOLDER = BASE_DIR / "outputs" / "charts"
PROCESSED_FOLDER = BASE_DIR / "data" / "processed"


os.makedirs(CHARTS_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

def load_data():
    customers = load_customer_data()

    print("\nCustomer data loaded for segmentation")
    print("Total customers:", len(customers))
    return customers


def prepare_data(customers):
    features = customers[
        ["annual_contract_value", "health_score", "monthly_active_users"]
    ].copy()

    imputer = SimpleImputer(strategy="median")
    features = imputer.fit_transform(features)
    scaler = StandardScaler()
    features = scaler.fit_transform(features)

    print("\nCustomer features prepared")
    print("Features used: 3")
    print("Feature scaling completed")
    return features


def find_optimal_clusters(features):

    inertia_values = []
    silhouette_values = []
    cluster_range = range(2, 11)

    print("\nEvaluating different cluster numbers")

    for k in cluster_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(features)
        inertia_values.append(kmeans.inertia_)
        score = silhouette_score(features, labels)
        silhouette_values.append(score)

        print("Clusters:", k)
        print("Inertia:", round(kmeans.inertia_, 2))
        print("Silhouette Score:", round(score, 4))
        print()

    plt.figure(figsize=(8, 5))
    plt.plot(list(cluster_range), inertia_values, marker="o")
    plt.title("Elbow Method for Customer Segmentation")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.grid(True)
    plt.savefig(CHARTS_FOLDER / "customer_elbow_method.png")
    plt.close()

    # Silhouette score chart
    plt.figure(figsize=(8, 5))
    plt.plot(list(cluster_range), silhouette_values, marker="o")
    plt.title("Silhouette Score for Customer Segmentation")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.grid(True)
    plt.savefig(CHARTS_FOLDER / "customer_silhouette_score.png")
    plt.close()

    best_index = silhouette_values.index(max(silhouette_values))
    best_k = list(cluster_range)[best_index]

    print("Best number of clusters:", best_k)
    print("Best Silhouette Score:", round(silhouette_values[best_index], 4))
    return best_k


def perform_segmentation(customers, features, best_k):
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    customers["customer_segment"] = kmeans.fit_predict(features)

    output_file = PROCESSED_FOLDER / "customer_segments.csv"
    customers.to_csv(output_file, index=False)

    print("\nCustomer segmentation completed")
    print("\nCustomer count in each segment:")
    print(customers["customer_segment"].value_counts().sort_index())

    print("\nCustomer segments saved successfully")
    print(output_file)
    return customers

def main():
    customers = load_data()
    features = prepare_data(customers)
    best_k = find_optimal_clusters(features)
    perform_segmentation(customers, features, best_k)


if __name__ == "__main__":
    customers = load_data()
    features = prepare_data(customers)
    best_k = find_optimal_clusters(features)
    perform_segmentation(customers, features, best_k)

