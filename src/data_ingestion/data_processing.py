import pandas as pd
from pathlib import Path
from src.data_ingestion.data_loader import DataLoader

BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


class DataProcessor:

    def __init__(self):
        self.processed_data = {}
        self.api_loader = DataLoader()

    def clean_dataframe(self, dataframe, name):
        print("\nCleaning", name)

        df = dataframe.copy()

        for column in df.columns:
            df[column] = df[column].map(
                lambda value: value.strip() if isinstance(value, str) else value
            )

        print("Missing values before cleaning:")
        print(df.isnull().sum().sum())

        df = df.drop_duplicates()
        numerical_columns = df.select_dtypes(include=["int64", "float64"]).columns

        for column in numerical_columns:
            if df[column].isnull().sum() > 0:
                median_value = df[column].median()
                df[column] = df[column].fillna(median_value)

        categorical_columns = df.select_dtypes(include=["object", "str", "category"]).columns

        for column in categorical_columns:
            if df[column].isnull().sum() > 0:
                mode_value = df[column].mode()

                if len(mode_value) > 0:
                    df[column] = df[column].fillna(mode_value[0])
        print("Missing values by column after cleaning:")
        print(df.isnull().sum().sum())

        date_columns = {
            "customers": ["signup_date", "renewal_date"],
            "sales": ["transaction_date"],
            "employees": ["hire_date"],
            "support_tickets": ["created_at"],
        }

        if name in date_columns:
            for column in date_columns[name]:
                df[column] = pd.to_datetime(df[column], errors="coerce")

        numeric_columns = {
            "customers": [
                "annual_contract_value",
                "health_score",
                "monthly_active_users",
            ],
            "sales": ["quantity", "unit_price", "discount_percent"],
            "support_tickets": ["first_response_minutes", "resolution_hours"],
        }

        if name in numeric_columns:
            for column in numeric_columns[name]:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        self.processed_data[name] = df

        print("Records after cleaning:", len(df))
        print("Missing values after cleaning:")
        print(df.isnull().sum().sum())
        print("Cleaning completed for", name)

        return df

    def process_all_data(self, all_data):
        for name, dataframe in all_data.items():
            cleaned_df = self.clean_dataframe(dataframe, name)

            if name in ["customers", "sales"]:
                cleaned_df.to_csv(PROCESSED_DIR / (name + ".csv"), index=False)

            elif name == "employees":
                cleaned_df.to_excel(PROCESSED_DIR / "employees.xlsx", index=False)

            elif name == "support_tickets":
                cleaned_df.to_json(
                    PROCESSED_DIR / "support_tickets.json",
                    orient="records",
                    indent=4,
                    date_format="iso",
                )

        print("\nAll datasets cleaned and saved successfully")
        return self.processed_data

    def enrich_customers(self):
        customers = self.processed_data["customers"].copy()

        print("\nCustomers loaded for API enrichment")
        print("Records:", len(customers))

        if "country_code" not in customers.columns:
            print("country_code column is missing")
            return None

        customers["country_code"] = (
            customers["country_code"].astype("string").str.strip().str.upper()
        )

        country_codes = customers["country_code"].dropna().unique()
        country_details = {}

        for country_code in country_codes:
            print("\nFetching details for:", country_code)
            api_url = "https://api.worldbank.org/v2/country/" + str(country_code)
            api_data = self.api_loader.get_api_data(api_url, params={"format": "json"})

            if api_data is None:
                continue

            if (
                isinstance(api_data, list)
                and len(api_data) > 1
                and isinstance(api_data[1], list)
                and len(api_data[1]) > 0
            ):

                country_data = api_data[1][0]
                returned_code = country_data.get("iso2Code", "").upper()

                if returned_code != country_code:
                    print("Country code mismatch")
                    print("Requested:", country_code)
                    print("Received:", returned_code)
                    continue

                country_details[country_code] = {
                    "country_name": country_data.get("name"),
                    "world_bank_region": country_data.get("region", {}).get("value"),
                    "income_level": country_data.get("incomeLevel", {}).get("value"),
                    "capital_city": country_data.get("capitalCity"),
                    "latitude": country_data.get("latitude"),
                    "longitude": country_data.get("longitude"),
                }
                print(
                    "Country information retrieved successfully:",
                    country_data.get("name"),
                )

            else:
                print("Country information not available:", country_code)

        new_columns = [
            "country_name",
            "world_bank_region",
            "income_level",
            "capital_city",
            "latitude",
            "longitude",
        ]

        for column in new_columns:
            customers[column] = customers["country_code"].map(
                lambda code: (
                    country_details.get(code, {}).get(column)
                    if pd.notna(code)
                    else None
                )
            )

        output_path = PROCESSED_DIR / "enriched_customers.csv"
        customers.to_csv(output_path, index=False)

        print("\nCustomer API enrichment completed")
        print("Total records:", len(customers))
        print("Countries enriched:", len(country_details))
        print("Total columns:", len(customers.columns))
        print("Saved to:", output_path)

        print("\nEnriched customer preview:")
        print(customers.head())
        return customers

    def merge_customer_sales(self, how):
        customers = self.processed_data["customers"]
        sales = self.processed_data["sales"]

        merged_data = pd.merge(
            customers,
            sales,
            on="customer_id",
            how=how,
            suffixes=("_customer", "_sales"),
        )
        print("\n", how.upper(), "JOIN")
        print("Total records:", len(merged_data))
        return merged_data

    def merge_sales_employees(self):
        sales = self.processed_data["sales"]
        employees = self.processed_data["employees"]

        merged_data = pd.merge(
            sales, employees, left_on="sales_rep_id", right_on="employee_id", how="left"
        )
        print("\nSales and employees merged")
        print("Total records:", len(merged_data))
        return merged_data

    def merge_tickets_customers(self):
        tickets = self.processed_data["support_tickets"]
        customers = self.processed_data["customers"]

        merged_data = pd.merge(
            tickets,
            customers,
            on="customer_id",
            how="left",
            suffixes=("_ticket", "_customer"),
        )
        print("\nTickets and customers merged")
        print("Total records:", len(merged_data))

        return merged_data


if __name__ == "__main__":

    loader = DataLoader()
    all_data = loader.load_all_data()
    processor = DataProcessor()

    # processing
    processor.process_all_data(all_data)
    print("\nData processing completed successfully")

    # API enrichment
    processor.enrich_customers()
    print("\nAPI enrichment completed successfully")

    # joins
    inner_data = processor.merge_customer_sales("inner")
    left_data = processor.merge_customer_sales("left")
    outer_data = processor.merge_customer_sales("outer")
    print("\nJoins completed successfully")

    sales_employee_data = processor.merge_sales_employees()
    ticket_customer_data = processor.merge_tickets_customers()
    print("\nMerges completed successfully")
