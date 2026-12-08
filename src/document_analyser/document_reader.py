from pathlib import Path
from pypdf import PdfReader
from docx import Document

BASE_DIR = Path(__file__).resolve().parents[2]
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"


class DocumentReader:
    def read_pdf(self, file_path):
        print("\nReading PDF document")
        reader = PdfReader(file_path)
        pages_text = []

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                pages_text.append(page_text)
        document_text = "\n".join(pages_text)

        return {
            "file_name": Path(file_path).name,
            "file_type": "PDF",
            "page_count": len(reader.pages),
            "text": document_text,
        }

    def read_word(self, file_path):
        print("\nReading Word document")

        document = Document(file_path)
        text_parts = []

        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                text_parts.append(paragraph.text)

        for table in document.tables:
            for row in table.rows:
                row_text = []

                for cell in row.cells:
                    row_text.append(cell.text)
                text_parts.append(" | ".join(row_text))
        document_text = "\n".join(text_parts)

        return {
            "file_name": Path(file_path).name,
            "file_type": "DOCX",
            "page_count": None,
            "text": document_text,
        }

    def read_text(self, file_path):
        print("\nReading text document")

        with open(file_path, "r", encoding="utf-8-sig") as file:
            document_text = file.read()
        return {
            "file_name": Path(file_path).name,
            "file_type": "TXT",
            "page_count": None,
            "text": document_text,
        }

    def read_document(self, file_path):
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError("Document not found: " + str(file_path))
        extension = file_path.suffix.lower()

        if extension == ".pdf":
            result = self.read_pdf(file_path)

        elif extension == ".docx":
            result = self.read_word(file_path)

        elif extension == ".txt":
            result = self.read_text(file_path)

        else:
            raise ValueError("Unsupported document format: " + extension)

        if not result["text"].strip():
            raise ValueError("No readable text found in the document")

        print("Document read successfully")
        print("File:", result["file_name"])
        print("Type:", result["file_type"])
        print("Extracted characters:", len(result["text"]))
        return result


if __name__ == "__main__":
    reader = DocumentReader()
    supported_files = []

    for file_path in DOCUMENTS_DIR.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in [
            ".pdf",
            ".docx",
            ".txt",
        ]:
            supported_files.append(file_path)

    if supported_files:
        sample_file = supported_files[0]

        print("Testing document reader")
        print("Selected file:", sample_file.name)

        result = reader.read_document(sample_file)

        print("\nExtracted text preview:")
        print(result["text"][:1000])

    else:
        print("No PDF, DOCX or TXT documents found.")
        print("Check the data/documents folder.")
