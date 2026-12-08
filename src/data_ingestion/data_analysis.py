from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import textwrap

BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"

CHARTS_DIR = BASE_DIR / "outputs" / "charts"
REPORTS_DIR = BASE_DIR / "reports"


CHARTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


class DataAnalyzer:

    def __init__(self):
        self.customers = pd.read_csv(PROCESSED_DIR / "customers.csv")
        self.sales = pd.read_csv(PROCESSED_DIR / "sales.csv")
        self.employees = pd.read_excel(PROCESSED_DIR / "employees.xlsx")
        self.support_tickets = pd.read_json(PROCESSED_DIR / "support_tickets.json")

        self.sales["transaction_date"] = pd.to_datetime(
            self.sales["transaction_date"], errors="coerce"
        )

        self.sales["revenue"] = (
            self.sales["quantity"]
            * self.sales["unit_price"]
            * (1 - self.sales["discount_percent"] / 100)
        )
        print("All processed datasets loaded successfully")

    def revenue_by_customer(self):
        result = self.sales.groupby("customer_id")["revenue"].sum().reset_index()
        print("\nRevenue by Customer")
        print(result.head())
        return result

    def sales_by_region(self):
        result = self.sales.groupby("region")["revenue"].sum().reset_index()
        print("\nRevenue by Region")
        print(result)
        return result

    def sales_by_product(self):
        result = self.sales.groupby("product")["revenue"].sum().reset_index()
        print("\nRevenue by Product")
        print(result)
        return result

    def sales_by_stage(self):
        result = (
            self.sales.groupby("sales_stage")["transaction_id"].count().reset_index()
        )
        print("\nSales by Stage")
        print(result)
        return result

    def tickets_by_category(self):
        result = (
            self.support_tickets.groupby("category")
            .size()
            .reset_index(name="ticket_count")
        )
        print("\nTickets by Category")
        print(result)
        return result

    def tickets_by_priority(self):
        result = (
            self.support_tickets.groupby("priority")
            .size()
            .reset_index(name="ticket_count")
        )
        print("\nTickets by Priority")
        print(result)
        return result

    def statistical_summary(self):
        datasets = {
            "Customers": self.customers,
            "Sales": self.sales,
            "Employees": self.employees,
            "Support Tickets": self.support_tickets,
        }
        print("\nSTATISTICAL SUMMARIES")

        for name, dataframe in datasets.items():
            print("\n", name)
            print("Records:", len(dataframe))
            print("Columns:", len(dataframe.columns))

            print("\nNumerical Summary:")
            print(dataframe.describe())

            print("\nMissing Values:")
            print(dataframe.isnull().sum())

            print("\nDuplicate Records:")
            print(dataframe.duplicated().sum())

    def monthly_revenue_chart(self):
        monthly_revenue = self.sales.dropna(subset=["transaction_date"]).copy()
        monthly_revenue["month"] = (
            monthly_revenue["transaction_date"].dt.to_period("M").astype(str)
        )
        result = monthly_revenue.groupby("month")["revenue"].sum().reset_index()

        plt.figure(figsize=(10, 5))
        plt.plot(result["month"], result["revenue"], marker="o")
        plt.title("Monthly Revenue")
        plt.xlabel("Month")
        plt.ylabel("Revenue")
        plt.xticks(rotation=45)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(CHARTS_DIR / "monthly_revenue.png")
        plt.show()
        plt.close()
        print("Monthly revenue chart saved")

    def region_revenue_chart(self):
        result = self.sales_by_region()
        plt.figure(figsize=(9, 5))
        plt.bar(result["region"], result["revenue"])
        plt.title("Revenue by Region")
        plt.xlabel("Region")
        plt.ylabel("Total Revenue")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(CHARTS_DIR / "revenue_by_region.png")
        plt.show()
        plt.close()
        print("Region revenue chart saved")

    def customer_value_histogram(self):
        plt.figure(figsize=(9, 5))
        plt.hist(
            self.customers["annual_contract_value"].dropna(), bins=10, edgecolor="black"
        )
        plt.title("Customer Annual Contract Value Distribution")
        plt.xlabel("Annual Contract Value")
        plt.ylabel("Number of Customers")
        plt.tight_layout()
        plt.savefig(CHARTS_DIR / "customer_value_histogram.png")
        plt.show()
        plt.close()
        print("Customer value histogram saved")

    def quantity_revenue_scatter(self):
        plt.figure(figsize=(9, 5))
        plt.scatter(self.sales["quantity"], self.sales["revenue"])
        plt.title("Quantity versus Revenue")
        plt.xlabel("Quantity")
        plt.ylabel("Revenue")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(CHARTS_DIR / "quantity_revenue_scatter.png")
        plt.show()
        plt.close()
        print("Quantity and revenue scatter chart saved")

    def ticket_category_chart(self):
        result = self.tickets_by_category()

        plt.figure(figsize=(8, 6))
        plt.pie(
            result["ticket_count"],
            labels=result["category"],
            autopct="%1.1f%%",
            startangle=90,
        )
        plt.title("Support Tickets by Category")
        plt.tight_layout()
        plt.savefig(CHARTS_DIR / "tickets_by_category.png")
        plt.show()
        plt.close()
        print("Ticket category chart saved")

    # Generate EDA report
    def generate_eda_report(self):
        datasets = {
            "Customers": self.customers,
            "Sales": self.sales,
            "Employees": self.employees,
            "Support Tickets": self.support_tickets,
        }
        report_lines = []
        report_lines.append("ENTERPRISE AI CUSTOMER INTELLIGENCE")
        report_lines.append("EXPLORATORY DATA ANALYSIS REPORT")
        report_lines.append("")

        report_lines.append("1. DATASET OVERVIEW")

        for name, dataframe in datasets.items():
            report_lines.append("")
            report_lines.append(name)
            report_lines.append("Total records: " + str(len(dataframe)))
            report_lines.append("Total columns: " + str(len(dataframe.columns)))
            report_lines.append(
                "Missing values: " + str(dataframe.isnull().sum().sum())
            )
            report_lines.append(
                "Duplicate records: " + str(dataframe.duplicated().sum())
            )
        report_lines.append("")

        report_lines.append("2. STATISTICAL SUMMARY")

        for name, dataframe in datasets.items():
            report_lines.append("")
            report_lines.append(name)
            numeric_data = dataframe.select_dtypes(include="number")

            if not numeric_data.empty:
                report_lines.extend(
                    numeric_data.describe().round(2).to_string().split("\n")
                )
            else:
                report_lines.append("No numerical columns available")

        report_lines.append("")
        report_lines.append("3. REVENUE ANALYSIS")
        total_revenue = self.sales["revenue"].sum()
        average_revenue = self.sales["revenue"].mean()
        report_lines.append("Total Revenue: " + str(round(total_revenue, 2)))
        report_lines.append(
            "Average Transaction Revenue: " + str(round(average_revenue, 2))
        )
        region_data = self.sales_by_region()

        report_lines.append("")
        report_lines.append("Revenue by Region:")
        report_lines.extend(region_data.round(2).to_string(index=False).split("\n"))
        report_lines.append("")

        report_lines.append("4. SUPPORT TICKET ANALYSIS")
        ticket_data = self.tickets_by_category()
        report_lines.extend(ticket_data.to_string(index=False).split("\n"))

        report_lines.append("")
        report_lines.append("5. CHARTS GENERATED")
        report_lines.append("1. Monthly Revenue - Line Chart")
        report_lines.append("2. Revenue by Region - Bar Chart")
        report_lines.append("3. Customer Value - Histogram")
        report_lines.append("4. Quantity vs Revenue - Scatter Plot")
        report_lines.append("5. Tickets by Category - Pie Chart")
        report_lines.append("")

        report_lines.append("END OF REPORT")
        report_path = REPORTS_DIR / "exploratory_report.pdf"

        with PdfPages(report_path) as pdf:
            lines_per_page = 42

            for start in range(0, len(report_lines), lines_per_page):
                page_lines = report_lines[start : start + lines_per_page]
                fig = plt.figure(figsize=(11.7, 8.3))
                page_text = "\n".join(page_lines)
                wrapped_text = "\n".join(
                    textwrap.fill(line, width=110) for line in page_text.split("\n")
                )
                fig.text(
                    0.05,
                    0.95,
                    wrapped_text,
                    fontsize=8,
                    verticalalignment="top",
                    family="monospace",
                )
                plt.axis("off")
                pdf.savefig(fig)
                plt.close(fig)

        print("\nEDA report generated successfully")
        print("Report saved to:", report_path)


if __name__ == "__main__":
    analyzer = DataAnalyzer()

    # analysis
    analyzer.revenue_by_customer()
    analyzer.sales_by_region()
    analyzer.sales_by_product()
    analyzer.sales_by_stage()
    analyzer.tickets_by_category()
    analyzer.tickets_by_priority()

    # charts
    analyzer.statistical_summary()
    analyzer.monthly_revenue_chart()
    analyzer.region_revenue_chart()
    analyzer.customer_value_histogram()
    analyzer.quantity_revenue_scatter()
    analyzer.ticket_category_chart()

    # eda
    analyzer.generate_eda_report()
