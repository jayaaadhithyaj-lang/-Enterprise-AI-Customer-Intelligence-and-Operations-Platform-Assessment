import re
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from src.common.config import Config

QDRANT_DIR = Config.QDRANT_DIR
COLLECTION_NAME = Config.QDRANT_COLLECTION
EMBEDDING_MODEL = Config.EMBEDDING_MODEL


class DocumentSearch:

    def __init__(self):
        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)

        print("Connecting to Qdrant...")
        self.client = QdrantClient(path=str(QDRANT_DIR))

        self.documents = []
        self.bm25 = None
        self.load_documents()

    def tokenize(self, text):
        return re.findall(r"\b[a-z0-9]+\b", text.lower())

    def get_metadata(self, payload):
        return {
            "source": payload.get("source"),
            "file_type": payload.get("file_type"),
            "page_number": payload.get("page_number"),
            "section": payload.get("section"),
            "document_date": payload.get("document_date"),
            "chunk_index": payload.get("chunk_index"),
        }

    def load_documents(self):
        print("Loading document chunks from Qdrant...")

        offset = None
        while True:
            records, next_offset = self.client.scroll(
                collection_name=COLLECTION_NAME,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                payload = record.payload or {}
                if payload.get("text"):
                    self.documents.append(
                        {
                            "id": str(record.id),
                            "text": payload["text"],
                            "metadata": self.get_metadata(payload),
                        }
                    )

            if next_offset is None:
                break
            offset = next_offset

        if not self.documents:
            print("No documents found in Qdrant")
            return

        tokenized_documents = [
            self.tokenize(document["text"]) for document in self.documents
        ]

        self.bm25 = BM25Okapi(tokenized_documents)
        print(f"Loaded {len(self.documents)} document chunks")

    def semantic_search(self, query, top_k=5):
        print("\nPerforming semantic search...")

        query_vector = self.embedding_model.encode(query).tolist()
        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        search_results = []
        for rank, point in enumerate(results.points, start=1):
            payload = point.payload or {}
            search_results.append(
                {
                    "id": str(point.id),
                    "text": payload.get("text", ""),
                    "metadata": self.get_metadata(payload),
                    "score": float(point.score),
                    "rank": rank,
                }
            )
        return search_results

    def keyword_search(self, query, top_k=5):
        print("\nPerforming BM25 keyword search...")

        if self.bm25 is None:
            return []
        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)

        if not any(score != 0 for score in scores):
            return []
        ranked_indices = sorted(
            range(len(scores)), key=lambda index: scores[index], reverse=True
        )

        search_results = []
        for index in ranked_indices:
            if scores[index] == 0:
                continue

            document = self.documents[index]
            search_results.append(
                {
                    "id": document["id"],
                    "text": document["text"],
                    "metadata": document["metadata"],
                    "score": float(scores[index]),
                }
            )

            if len(search_results) >= top_k:
                break
        return search_results

    def hybrid_search(self, query, top_k=5, rrf_k=60):
        print("\nPerforming hybrid search...")

        semantic_results = self.semantic_search(query, top_k=top_k)
        keyword_results = self.keyword_search(query, top_k=top_k)
        combined_results = {}

        for rank, result in enumerate(semantic_results, start=1):
            document_id = result["id"]
            combined_results[document_id] = {
                "id": document_id,
                "text": result["text"],
                "metadata": result["metadata"],
                "hybrid_score": 1 / (rrf_k + rank),
            }

        for rank, result in enumerate(keyword_results, start=1):
            document_id = result["id"]

            if document_id in combined_results:
                combined_results[document_id]["hybrid_score"] += 1 / (rrf_k + rank)
            else:
                combined_results[document_id] = {
                    "id": document_id,
                    "text": result["text"],
                    "metadata": result["metadata"],
                    "hybrid_score": 1 / (rrf_k + rank),
                }

        final_results = sorted(
            combined_results.values(),
            key=lambda item: item["hybrid_score"],
            reverse=True,
        )
        return final_results[:top_k]

    def close(self):
        self.client.close()
        print("\nQdrant connection closed")


if __name__ == "__main__":
    search_engine = DocumentSearch()
    try:
        query = "What are the company security policies?"
        print("\nSearch query:", query)

        results = search_engine.hybrid_search(query=query, top_k=5)
        print("\nHybrid Search Results")

        for index, result in enumerate(results, start=1):
            print(f"\nResult {index}")
            print("Source:", result["metadata"]["source"])
            print("Page:", result["metadata"]["page_number"])
            print("Section:", result["metadata"]["section"])
            print("Date:", result["metadata"]["document_date"])
            print("Score:", round(result["hybrid_score"], 4))
            print("Content:", result["text"][:500])
    finally:
        search_engine.close()
