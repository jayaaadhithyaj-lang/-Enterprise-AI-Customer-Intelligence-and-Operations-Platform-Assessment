import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
import pandas as pd
from src.common.config import Config


class SalesQueryTool:
    def __init__(self):
        self.path = Path(Config.DATA_DIR) / "processed" / "sales.csv"

    def query_sales(self, metric="revenue", group_by=None, filters=None,
                    start_date=None, end_date=None, limit=20):
        allowed_metrics = {"revenue", "quantity", "transactions"}
        allowed_groups = {
            "customer_id", "sales_rep_id", "product", "sales_stage",
            "region", "payment_status"
        }
        if metric not in allowed_metrics:
            raise ValueError("Unsupported sales metric.")
        if group_by is not None and group_by not in allowed_groups:
            raise ValueError("Unsupported group_by column.")
        if not 1 <= int(limit) <= 100:
            raise ValueError("limit must be between 1 and 100.")

        data = pd.read_csv(self.path)
        required = {
            "transaction_id", "customer_id", "sales_rep_id", "transaction_date",
            "product", "quantity", "unit_price", "discount_percent",
            "sales_stage", "region", "payment_status"
        }
        if not required.issubset(data.columns):
            raise ValueError("Sales CSV is missing required columns.")

        data["transaction_date"] = pd.to_datetime(data["transaction_date"], errors="coerce")
        for col in ("quantity", "unit_price", "discount_percent"):
            data[col] = pd.to_numeric(data[col], errors="coerce").fillna(0)
        data["revenue"] = (
            data["quantity"] * data["unit_price"] *
            (1 - data["discount_percent"] / 100)
        )

        for column, value in (filters or {}).items():
            if column not in required:
                raise ValueError(f"Unsupported filter column: {column}")
            data = data[data[column].astype(str).str.lower() == str(value).lower()]

        if start_date:
            data = data[data["transaction_date"] >= pd.Timestamp(start_date)]
        if end_date:
            data = data[data["transaction_date"] <= pd.Timestamp(end_date)]

        total = (
            len(data) if metric == "transactions"
            else float(data[metric].sum())
        )
        results = []
        if group_by:
            grouped = data.groupby(group_by, dropna=False)
            values = grouped.size() if metric == "transactions" else grouped[metric].sum()
            results = [
                {group_by: str(key), "value": float(value) if metric != "transactions" else int(value)}
                for key, value in values.sort_values(ascending=False).head(int(limit)).items()
            ]

        return {
            "metric": metric, "group_by": group_by, "total": total,
            "matching_transactions": len(data), "results": results
        }



class HybridSearchTool:
    def __init__(self, search=None):
        from src.knowledge_assistant.search import DocumentSearch
        self.search = search or DocumentSearch()

    def search_documents(self, query, top_k=5):
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")
        if not 1 <= int(top_k) <= 20:
            raise ValueError("top_k must be between 1 and 20.")
        results = self.search.hybrid_search(query.strip(), top_k=int(top_k), rrf_k=60)
        return {"query": query, "results_found": len(results), "results": results}

    def close(self):
        self.search.close()



class TicketPredictionTool:
    def predict(self, ticket_text):
        if not ticket_text or not ticket_text.strip():
            raise ValueError("Ticket text cannot be empty.")
        from src.ticket_intelligence.classification import TicketClassifier
        classifier = TicketClassifier()
        return {
            "ticket_text": ticket_text,
            "predictions": classifier.predict_ticket(ticket_text.strip())
        }



def fetch_country_info(country):
    """Fetch public country information from the current REST Countries v5 API."""
    if not country or not country.strip():
        raise ValueError("Country name is required.")

    query = urllib.parse.quote(country.strip())
    url = f"https://api.restcountries.com/countries/v5/names.common/{query}"
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Enterprise-AI-Agent/1.0",
            "Authorization": "Bearer rc_live_demo"
        }
    )

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))

        # v5 wraps successful country records inside data.objects.
        if isinstance(payload, dict) and payload.get("errors"):
            messages = [
                error.get("message", "Unknown API error")
                for error in payload["errors"]
                if isinstance(error, dict)
            ]
            return {"success": False, "error": "; ".join(messages)}

        records = payload.get("data", {}).get("objects", [])
        if not records:
            return {"success": False, "error": f"No country found for: {country}"}

        item = records[0]
        return {
            "success": True,
            "name": item.get("names", {}).get("common"),
            "official_name": item.get("names", {}).get("official"),
            "capital": item.get("capitals", []),
            "region": item.get("region"),
            "subregion": item.get("subregion"),
            "population": item.get("population"),
            "currencies": item.get("currencies", [])
        }

    except urllib.error.HTTPError as error:
        return {"success": False, "error": f"HTTP error: {error.code}"}
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        return {"success": False, "error": f"External API request failed: {error}"}



def mock_email(action, recipient, subject, body):
    """Drafts email or returns an approval request; never sends real email."""
    if action not in {"draft", "send"}:
        raise ValueError("action must be 'draft' or 'send'.")
    if not recipient or not subject or not body:
        raise ValueError("recipient, subject and body are required.")
    email = {"recipient": recipient, "subject": subject, "body": body}
    if action == "draft":
        return {"status": "draft_created", "email": email}
    return {
        "status": "pending_approval",
        "message": "Email has NOT been sent. Human approval is required.",
        "pending_action": {"action_type": "send_email", "payload": email}
    }



def mock_crm_update(customer_id, field, value):
    """Creates an approval request; does not modify a real CRM."""
    allowed_fields = {"customer_status", "account_owner", "plan", "notes"}
    if not customer_id:
        raise ValueError("customer_id is required.")
    if field not in allowed_fields:
        raise ValueError("This CRM field cannot be updated.")
    return {
        "status": "pending_approval",
        "message": "CRM update has NOT been applied. Human approval is required.",
        "pending_action": {
            "action_type": "crm_update",
            "payload": {"customer_id": customer_id, "field": field, "value": value}
        }
    }



def generate_summary_report():
    """Creates a concise sales summary from the cleaned sales CSV."""
    path = Path(Config.DATA_DIR) / "processed" / "sales.csv"
    data = pd.read_csv(path)
    for col in ("quantity", "unit_price", "discount_percent"):
        data[col] = pd.to_numeric(data[col], errors="coerce").fillna(0)
    data["revenue"] = (
        data["quantity"] * data["unit_price"] *
        (1 - data["discount_percent"] / 100)
    )
    region_totals = data.groupby("region")["revenue"].sum().sort_values(ascending=False)
    return {
        "report_type": "sales_summary",
        "transactions": int(len(data)),
        "total_revenue": round(float(data["revenue"].sum()), 2),
        "average_transaction_revenue": round(float(data["revenue"].mean()), 2),
        "revenue_by_region": {
            str(region): round(float(amount), 2)
            for region, amount in region_totals.items()
        }
    }



SALES_QUERY_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "query_sales",
        "description": "Query sales revenue, quantity or transaction counts.",
        "parameters": {
            "type": "object",
            "properties": {
                "metric": {"type": "string", "enum": ["revenue", "quantity", "transactions"]},
                "group_by": {
                    "type": ["string", "null"],
                    "enum": [None, "customer_id", "sales_rep_id", "product", "sales_stage", "region", "payment_status"]
                },
                "filters": {"type": "object"},
                "start_date": {"type": ["string", "null"]},
                "end_date": {"type": ["string", "null"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100}
            },
            "required": []
        }
    }
}

HYBRID_SEARCH_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "hybrid_search",
        "description": "Search company documents using semantic and keyword search.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20}
            },
            "required": ["query"]
        }
    }
}

TICKET_PREDICTION_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "predict_ticket",
        "description": "Predict ticket category, priority, sentiment and intent.",
        "parameters": {
            "type": "object",
            "properties": {"ticket_text": {"type": "string"}},
            "required": ["ticket_text"]
        }
    }
}

EXTERNAL_API_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "fetch_country_info",
        "description": "Fetch public country information from a live REST API.",
        "parameters": {
            "type": "object",
            "properties": {"country": {"type": "string"}},
            "required": ["country"]
        }
    }
}

EMAIL_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "mock_email",
        "description": "Create an email draft or request approval before mock sending.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["draft", "send"]},
                "recipient": {"type": "string"},
                "subject": {"type": "string"},
                "body": {"type": "string"}
            },
            "required": ["action", "recipient", "subject", "body"]
        }
    }
}

CRM_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "mock_crm_update",
        "description": "Request human approval for a mock CRM update.",
        "parameters": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "field": {"type": "string", "enum": ["customer_status", "account_owner", "plan", "notes"]},
                "value": {"type": "string"}
            },
            "required": ["customer_id", "field", "value"]
        }
    }
}

SUMMARY_REPORT_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "generate_summary_report",
        "description": "Generate a summary report from processed sales data.",
        "parameters": {"type": "object", "properties": {}, "required": []}
    }
}

AGENT_TOOL_SCHEMAS = [
    SALES_QUERY_TOOL_SCHEMA, HYBRID_SEARCH_TOOL_SCHEMA,
    TICKET_PREDICTION_TOOL_SCHEMA, EXTERNAL_API_TOOL_SCHEMA,
    EMAIL_TOOL_SCHEMA, CRM_TOOL_SCHEMA, SUMMARY_REPORT_TOOL_SCHEMA
]



if __name__ == "__main__":
    print("BUSINESS AGENT TOOLS TEST")

    sales_tool = SalesQueryTool()
    print("\\nTotal sales revenue:")
    print(sales_tool.query_sales())
    print("\\nRevenue by region:")
    print(sales_tool.query_sales(group_by="region"))

    print("\\nHybrid document search:")
    search_tool = HybridSearchTool()
    try:
        print(search_tool.search_documents("company information security policy", top_k=3))
    finally:
        search_tool.close()

    print("\\nTicket prediction:")
    print(TicketPredictionTool().predict(
        "The customer cannot log in to the account and needs urgent help."
    ))

    print("\\nExternal API:")
    print(fetch_country_info("India"))

    print("\\nMock email draft:")
    print(mock_email("draft", "customer@example.com", "Support update",
                     "We are reviewing your request."))

    print("\\nMock email send approval:")
    print(mock_email("send", "customer@example.com", "Support update",
                     "We are reviewing your request."))

    print("\\nMock CRM update approval:")
    print(mock_crm_update("CUST-001", "customer_status", "At Risk"))

    print("\\nSummary report:")
    print(generate_summary_report())

    print("\\nBusiness agent tools testing completed.")