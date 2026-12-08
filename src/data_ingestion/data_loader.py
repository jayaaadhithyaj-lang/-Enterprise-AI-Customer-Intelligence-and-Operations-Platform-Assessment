import pandas as pd
import json
import requests
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = BASE_DIR / "data" / "raw"


class DataLoader:

    def __init__(self):
        self.customers = None
        self.sales = None
        self.employees = None
        self.support_tickets = None

    def load_customers(self):
        file_path = RAW_DATA_DIR / "customers.csv"
        self.customers = pd.read_csv(file_path)

        print("Customers loaded successfully")
        print("Records:", len(self.customers))
        return self.customers

    def load_sales(self):
        file_path = RAW_DATA_DIR / "sales.csv"
        self.sales = pd.read_csv(file_path)

        print("Sales loaded successfully")
        print("Records:", len(self.sales))
        return self.sales

    def load_employees(self):
        file_path = RAW_DATA_DIR / "employees.xlsx"
        self.employees = pd.read_excel(file_path)

        print("Employees loaded successfully")
        print("Records:", len(self.employees))
        return self.employees

    def load_support_tickets(self):
        file_path = RAW_DATA_DIR / "support_tickets.json"
        with open(file_path, "r", encoding="utf-8") as file:
            ticket_data = json.load(file)
        self.support_tickets = pd.DataFrame(ticket_data)

        print("Support tickets loaded successfully")
        print("Records:", len(self.support_tickets))
        return self.support_tickets

    def load_all_data(self):
        self.load_customers()
        self.load_sales()
        self.load_employees()
        self.load_support_tickets()
        print("\nAll datasets loaded successfully")
        return {
            "customers": self.customers,
            "sales": self.sales,
            "employees": self.employees,
            "support_tickets": self.support_tickets,
        }

    def get_api_data(self, api_url, params=None):
        try:
            response = requests.get(api_url, params=params, timeout=10)
            response.raise_for_status()
            api_data = response.json()

            print("API data loaded successfully")
            return api_data

        except requests.exceptions.Timeout:
            print("API request timed out")
            return None

        except requests.exceptions.HTTPError as error:
            print("HTTP error:", error)
            return None

        except requests.exceptions.RequestException as error:
            print("API connection error:", error)
            return None

        except ValueError:
            print("Invalid JSON response from API")
            return None


if __name__ == "__main__":
    loader = DataLoader()
    all_data = loader.load_all_data()

    print("\nDataset overview")

    for name, dataframe in all_data.items():
        print("\n", name)
        print(dataframe.head())
