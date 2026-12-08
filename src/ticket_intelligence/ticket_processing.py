import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]


DATA_FILE = BASE_DIR / "data" / "processed" / "support_tickets.json"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "ticket_training_data.csv"


class TicketProcessor:

    def load_tickets(self):
        print("Loading support tickets")

        tickets = pd.read_json(DATA_FILE)

        print("Total tickets loaded:", len(tickets))
        return tickets

    def clean_tickets(self, tickets):
        print("\nCleaning support tickets")

        tickets = tickets.copy()
        tickets = tickets.drop_duplicates()

        for column in tickets.select_dtypes(include=["object", "str"]).columns:
            tickets[column] = tickets[column].map(
                lambda value: value.strip() if isinstance(value, str) else value
            )

        tickets["created_at"] = pd.to_datetime(tickets["created_at"], errors="coerce")

        tickets["first_response_minutes"] = pd.to_numeric(
            tickets["first_response_minutes"], errors="coerce"
        )

        tickets["resolution_hours"] = pd.to_numeric(
            tickets["resolution_hours"], errors="coerce"
        )

        tickets = tickets.dropna(
            subset=["subject", "category", "priority", "customer_sentiment"]
        )

        print("Tickets after cleaning:", len(tickets))
        return tickets

    def create_ticket_text(self, tickets):
        print("\nPreparing ticket text")

        tickets = tickets.copy()
        tickets["ticket_text"] = tickets["subject"].str.lower()
        return tickets

    def create_intent(self, tickets):
        print("\nCreating ticket intent")

        tickets = tickets.copy()
        intent_mapping = {
            "Invoice question": "billing_question",
            "Integration sync delay": "integration_issue",
            "Unexpected application error": "bug_report",
            "Request for usage guidance": "how_to_request",
            "Dashboard loading slowly": "performance_issue",
            "Unable to access workspace": "account_access_issue",
        }

        tickets["intent"] = tickets["subject"].map(intent_mapping)

        print("Intent labels created")
        return tickets

    def save_tickets(self, tickets):
        tickets.to_csv(OUTPUT_FILE, index=False)

        print("\nPrepared ticket data saved successfully")
        print("File:", OUTPUT_FILE)

    def process_tickets(self):
        tickets = self.load_tickets()
        tickets = self.clean_tickets(tickets)
        tickets = self.create_ticket_text(tickets)
        tickets = self.create_intent(tickets)

        self.save_tickets(tickets)

        print("\nTicket processing completed")
        print("\nCategory distribution:")
        print(tickets["category"].value_counts())

        print("\nPriority distribution:")
        print(tickets["priority"].value_counts())

        print("\nSentiment distribution:")
        print(tickets["customer_sentiment"].value_counts())

        print("\nIntent distribution:")
        print(tickets["intent"].value_counts())
        return tickets


if __name__ == "__main__":
    processor = TicketProcessor()
    processor.process_tickets()
