import pandas as pd
import pytest
import requests
import json

import src.data_ingestion.data_loader as loader_module
import src.data_ingestion.data_processing as processing_module
from src.data_ingestion.data_loader import DataLoader
from src.data_ingestion.data_processing import DataProcessor


def test_load_all_data(tmp_path, monkeypatch):
    monkeypatch.setattr(loader_module, "RAW_DATA_DIR", tmp_path)

    pd.DataFrame({"customer_id": [1]}).to_csv(tmp_path / "customers.csv", index=False)
    pd.DataFrame({"customer_id": [1]}).to_csv(tmp_path / "sales.csv", index=False)
    pd.DataFrame({"employee_id": [101]}).to_excel(
        tmp_path / "employees.xlsx", index=False
    )

    with open(tmp_path / "support_tickets.json", "w") as file:
        json.dump([{"ticket_id": 1}], file)
    data = DataLoader().load_all_data()
    assert len(data) == 4


def test_api_request(monkeypatch):
    loader = DataLoader()

    class FakeResponse:

        def raise_for_status(self):
            pass

        def json(self):
            return {"country": "India"}

    monkeypatch.setattr(
        loader_module.requests, "get", lambda *args, **kwargs: FakeResponse()
    )
    assert loader.get_api_data("test") == {"country": "India"}

    def failed_request(*args, **kwargs):
        raise requests.exceptions.Timeout

    monkeypatch.setattr(loader_module.requests, "get", failed_request)

    assert loader.get_api_data("test") is None


def test_data_cleaning():
    data = pd.DataFrame(
        {
            "customer_id": [1, 2, 2],
            "company_name": [" A ", "B", "B"],
            "annual_contract_value": [1000, None, None],
            "signup_date": ["2025-01-01", "2025-02-01", "2025-02-01"],
            "renewal_date": ["2026-01-01", "2026-02-01", "2026-02-01"],
            "health_score": [80, 70, 70],
            "monthly_active_users": [10, 20, 20],
        }
    )
    result = DataProcessor().clean_dataframe(data, "customers")

    assert len(result) == 2
    assert result.isnull().sum().sum() == 0
    assert result.iloc[0]["company_name"] == "A"


def test_process_data(tmp_path, monkeypatch):
    monkeypatch.setattr(processing_module, "PROCESSED_DIR", tmp_path)
    processor = DataProcessor()

    data = {
        "customers": pd.DataFrame(
            {
                "customer_id": [1],
                "company_name": ["A"],
                "signup_date": ["2025-01-01"],
                "renewal_date": ["2026-01-01"],
                "annual_contract_value": [1000],
                "health_score": [80],
                "monthly_active_users": [10],
            }
        ),
        "sales": pd.DataFrame(
            {
                "customer_id": [1],
                "transaction_date": ["2025-02-01"],
                "quantity": [10],
                "unit_price": [100],
                "discount_percent": [5],
            }
        ),
        "employees": pd.DataFrame({"employee_id": [101], "hire_date": ["2024-01-01"]}),
        "support_tickets": pd.DataFrame(
            {
                "ticket_id": [1],
                "customer_id": [1],
                "created_at": ["2025-03-01"],
                "first_response_minutes": [30],
                "resolution_hours": [5],
            }
        ),
    }
    processor.process_all_data(data)

    assert len(processor.processed_data) == 4
    assert (tmp_path / "customers.csv").exists()
    assert (tmp_path / "sales.csv").exists()
    assert (tmp_path / "employees.xlsx").exists()
    assert (tmp_path / "support_tickets.json").exists()


def test_customer_enrichment(monkeypatch, tmp_path):
    monkeypatch.setattr(processing_module, "PROCESSED_DIR", tmp_path)
    processor = DataProcessor()

    processor.processed_data["customers"] = pd.DataFrame(
        {"customer_id": [1], "country_code": ["IN"]}
    )

    def fake_api(*args, **kwargs):
        return [
            {},
            [
                {
                    "iso2Code": "IN",
                    "name": "India",
                    "region": {"value": "South Asia"},
                    "incomeLevel": {"value": "High income"},
                    "capitalCity": "New Delhi",
                    "latitude": "28.6",
                    "longitude": "77.2",
                }
            ],
        ]

    monkeypatch.setattr(processor.api_loader, "get_api_data", fake_api)

    result = processor.enrich_customers()

    assert result.loc[0, "country_name"] == "India"
    assert (tmp_path / "enriched_customers.csv").exists()


def test_data_joins():
    processor = DataProcessor()
    processor.processed_data = {
        "customers": pd.DataFrame(
            {"customer_id": [1, 2, 3], "company_name": ["A", "B", "C"]}
        ),
        "sales": pd.DataFrame(
            {"customer_id": [1, 2, 4], "sales_rep_id": [101, 102, 101]}
        ),
        "employees": pd.DataFrame(
            {"employee_id": [101, 102], "name": ["John", "David"]}
        ),
        "support_tickets": pd.DataFrame({"ticket_id": [1], "customer_id": [1]}),
    }

    assert len(processor.merge_customer_sales("inner")) == 2
    assert len(processor.merge_customer_sales("left")) == 3
    assert len(processor.merge_customer_sales("outer")) == 4

    assert len(processor.merge_sales_employees()) == 3
    assert len(processor.merge_tickets_customers()) == 1
