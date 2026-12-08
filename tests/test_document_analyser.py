import json
import pytest
from docx import Document
import src.document_analyser.document_analysis as analysis_module
from src.document_analyser.document_reader import DocumentReader
from src.document_analyser.document_analysis import DocumentAnalyzer


def test_read_documents(tmp_path, monkeypatch):
    reader = DocumentReader()

    txt_file = tmp_path / "sample.txt"
    txt_file.write_text("Python Developer", encoding="utf-8")
    txt_result = reader.read_document(txt_file)

    assert "Python Developer" in txt_result["text"]

    docx_file = tmp_path / "sample.docx"
    document = Document()
    document.add_paragraph("Machine Learning Engineer")
    document.save(docx_file)
    docx_result = reader.read_document(docx_file)

    assert "Machine Learning Engineer" in docx_result["text"]

    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"sample pdf")
    monkeypatch.setattr(
        reader,
        "read_pdf",
        lambda path: {
            "file_name": "sample.pdf",
            "file_type": "PDF",
            "page_count": 1,
            "text": "Sample PDF content",
        },
    )
    pdf_result = reader.read_document(pdf_file)

    assert pdf_result["file_type"] == "PDF"
    assert "Sample PDF content" in pdf_result["text"]


def test_invalid_documents(tmp_path):
    reader = DocumentReader()
    missing_file = tmp_path / "missing.pdf"
    with pytest.raises(FileNotFoundError):
        reader.read_document(missing_file)
    unsupported_file = tmp_path / "sample.xlsx"
    unsupported_file.write_text("Sample content")

    with pytest.raises(ValueError):
        reader.read_document(unsupported_file)


def test_prompts_and_example(monkeypatch):
    monkeypatch.setattr(analysis_module, "API_KEY", "test-api-key")
    analyzer = DocumentAnalyzer()
    prompt = analyzer.create_system_prompt()
    example = json.loads(analyzer.create_example())

    assert "valid JSON" in prompt
    assert example["candidate_name"] == "John Smith"
    assert example["job_suitability_score"] == 80


def test_analyze_document(monkeypatch):
    monkeypatch.setattr(analysis_module, "API_KEY", "test-api-key")
    analyzer = DocumentAnalyzer()
    fake_result = {
        "document_type": "resume",
        "candidate_name": "John Smith",
        "email": "john@example.com",
        "phone": "9876543210",
        "skills": ["Python", "SQL"],
        "experience_years": 2,
        "education": ["Computer Science"],
        "certifications": [],
        "job_title": "Python Developer",
        "job_suitability_score": 80,
        "strengths": ["Python knowledge"],
        "gaps": [],
        "reasoning_summary": "The candidate has relevant skills.",
        "evidence": ["Python is listed in the resume."],
    }

    class FakeResponse:

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": json.dumps(fake_result)}}]}

    monkeypatch.setattr(
        analysis_module.requests, "post", lambda *args, **kwargs: FakeResponse()
    )

    result = analyzer.analyze_document(
        document_text="John Smith is a Python developer.",
        document_type="resume",
        job_description="Python Developer",
    )

    assert result["candidate_name"] == "John Smith"
    assert result["job_suitability_score"] == 80
    assert "Python" in result["skills"]
    assert result["source_text_truncated"] is False


def test_input_and_api_key_validation(monkeypatch):
    monkeypatch.setattr(analysis_module, "API_KEY", "test-api-key")
    analyzer = DocumentAnalyzer()

    with pytest.raises(ValueError):
        analyzer.analyze_document("")

    monkeypatch.setattr(analysis_module, "API_KEY", None)

    with pytest.raises(ValueError):
        DocumentAnalyzer()
