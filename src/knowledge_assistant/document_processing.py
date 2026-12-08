import uuid
import re
from datetime import datetime
from pathlib import Path
import pymupdf
import pandas as pd
from docx import Document
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from src.common.config import Config

DOCUMENTS_DIR = Config.DATA_DIR / "documents"
QDRANT_DIR = Config.QDRANT_DIR

COLLECTION_NAME = Config.QDRANT_COLLECTION

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

EMBEDDING_MODEL = Config.EMBEDDING_MODEL


class DocumentProcessor:

    def __init__(self):
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        QDRANT_DIR.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(QDRANT_DIR))
        self.create_collection()

    def create_collection(self):
        if not self.client.collection_exists(COLLECTION_NAME):
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE),
            )
            print("Qdrant collection created")
        else:
            print("Qdrant collection already exists")

    def get_pdf_date(self, metadata):
        creation_date = metadata.get("creationDate")

        if creation_date:
            match = re.search(r"D:(\d{8})", creation_date)
            if match:
                try:
                    return (
                        datetime.strptime(match.group(1), "%Y%m%d").date().isoformat()
                    )
                except ValueError:
                    pass
        return None

    def get_section(self, text):
        for line in text.splitlines():
            heading = line.strip()

            if not heading or len(heading) > 120:
                continue

            if re.match(
                r"^(SECTION\s+\d+|" r"\d+(?:\.\d+)*[.)]?\s+\S)", heading, re.IGNORECASE
            ):
                return heading
        return None

    def read_pdf(self, file_path):
        documents = []
        with pymupdf.open(file_path) as pdf:
            document_date = self.get_pdf_date(pdf.metadata or {})

            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text()
                if text.strip():
                    documents.append(
                        {
                            "text": text,
                            "page_number": page_number,
                            "document_date": document_date,
                        }
                    )
        return documents

    def read_word(self, file_path):
        document = Document(file_path)

        text = []
        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                text.append(paragraph.text)

        for table in document.tables:
            for row in table.rows:
                row_text = " ".join(cell.text for cell in row.cells)
                text.append(row_text)

        created_date = document.core_properties.created
        document_date = created_date.date().isoformat() if created_date else None
        return [
            {
                "text": "\n".join(text),
                "page_number": None,
                "document_date": document_date,
            }
        ]

    def read_csv(self, file_path):
        data = pd.read_csv(file_path)

        text = data.to_string(index=False)
        return [{"text": text, "page_number": None, "document_date": None}]

    def read_txt(self, file_path):
        with open(file_path, "r", encoding="utf-8-sig") as file:
            text = file.read()
        return [{"text": text, "page_number": None, "document_date": None}]

    def read_document(self, file_path):
        extension = file_path.suffix.lower()

        if extension == ".pdf":
            return self.read_pdf(file_path)

        elif extension == ".docx":
            return self.read_word(file_path)

        elif extension == ".csv":
            return self.read_csv(file_path)

        elif extension == ".txt":
            return self.read_txt(file_path)

        else:
            raise ValueError(f"Unsupported document format: {extension}")

    def create_chunks(self, text):
        chunks = []
        start = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= len(text):
                break
            start += CHUNK_SIZE - CHUNK_OVERLAP
        return chunks

    def process_documents(self):
        all_chunks = []
        supported_extensions = [".pdf", ".docx", ".csv", ".txt"]

        for file_path in DOCUMENTS_DIR.rglob("*"):
            if file_path.suffix.lower() not in supported_extensions:
                continue

            print(f"Processing: {file_path.name}")

            pages = self.read_document(file_path)
            current_section = None

            for page in pages:
                chunks = self.create_chunks(page["text"])
                for index, chunk in enumerate(chunks):
                    detected_section = self.get_section(chunk)
                    if detected_section:
                        current_section = detected_section
                    metadata = {
                        "source": file_path.name,
                        "file_type": file_path.suffix.lower(),
                        "page_number": page["page_number"],
                        "section": current_section,
                        "document_date": page["document_date"],
                        "chunk_index": index,
                    }
                    all_chunks.append({"text": chunk, "metadata": metadata})
        return all_chunks

    def store_in_qdrant(self, chunks):
        if not chunks:
            print("No document chunks found")
            return

        texts = [item["text"] for item in chunks]
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        points = []

        for index, item in enumerate(chunks):
            unique_text = (
                item["metadata"]["source"]
                + str(item["metadata"]["page_number"])
                + str(item["metadata"]["chunk_index"])
                + item["text"]
            )
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, unique_text))
            point = PointStruct(
                id=point_id,
                vector=embeddings[index].tolist(),
                payload={"text": item["text"], **item["metadata"]},
            )
            points.append(point)

        self.client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"Successfully stored {len(points)} chunks in Qdrant")

    def run(self):
        print("Starting document processing")

        chunks = self.process_documents()
        print(f"Total chunks created: {len(chunks)}")

        self.store_in_qdrant(chunks)
        print("Document processing completed")


if __name__ == "__main__":

    processor = DocumentProcessor()
    try:
        processor.run()
    finally:
        processor.client.close()
        print("Qdrant connection closed")
