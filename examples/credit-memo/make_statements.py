"""Writes the clients' financial statements as PDFs, in clients/<client>/. Fictional data.

The PDFs are in the repository already: run this only after changing the numbers below.

    uv run --with reportlab python make_statements.py

Amounts are in thousands of euros. Each year's statements balance: assets equal equity
plus liabilities, and EBITDA is revenue and other income less operating costs.
"""

from pathlib import Path

HERE = Path(__file__).parent
NOTICE = "Fictional company, made up for the domyn-agents credit memo example."

YEARS = (2023, 2024, 2025)

CLIENTS = {
    "officine-brambati": {
        "name": "Officine Brambati Srl",
        "about": "Machined components for agricultural machinery, Brescia",
        "income": {
            "Revenue": (18400, 19600, 21200),
            "Other income": (0, 0, 0),
            "Cost of goods sold": (-10300, -10900, -11700),
            "Personnel costs": (-3900, -4100, -4400),
            "Other operating costs": (-1600, -1700, -1900),
            "EBITDA": (2600, 2900, 3200),
            "Depreciation and amortisation": (-900, -950, -1000),
            "Operating result (EBIT)": (1700, 1950, 2200),
            "Interest expense": (-260, -240, -220),
            "Result before taxes": (1440, 1710, 1980),
            "Income taxes": (-346, -410, -475),
            "Net income": (1094, 1300, 1505),
        },
        "assets": {
            "Fixed assets": (8400, 8800, 9300),
            "Inventory": (3100, 3300, 3500),
            "Trade receivables": (5700, 5950, 6300),
            "Cash": (1300, 1500, 1900),
            "Total assets": (18500, 19550, 21000),
        },
        "liabilities": {
            "Equity": (8600, 9600, 10800),
            "Bank loans, due within a year": (1400, 1300, 1200),
            "Bank loans, due after a year": (5000, 5000, 5100),
            "Trade payables": (2800, 2900, 3100),
            "Other liabilities": (700, 750, 800),
            "Total equity and liabilities": (18500, 19550, 21000),
        },
        "cash_flow": {
            "Cash flow from operations": (2100, 2400, 2700),
            "Capital expenditure": (-1100, -1350, -1500),
            "Loan repayments": (-900, -1000, -1000),
        },
        "notes": {
            2023: "No non-recurring items. Order book at year end: 7.9 million.",
            2024: "No non-recurring items. New CNC line in operation from March.",
            2025: (
                "No non-recurring items. Order book at year end: 9.6 million, the largest "
                "customer accounting for 14% of revenue."
            ),
        },
    },
    "lumen-retail": {
        "name": "Lumen Retail Srl",
        "about": "Home lighting shops, eleven stores in Piedmont and Liguria",
        "income": {
            "Revenue": (9800, 8900, 7600),
            "Other income": (0, 0, 0),
            "Cost of goods sold": (-5400, -5000, -4400),
            "Personnel costs": (-2300, -2250, -2100),
            "Other operating costs": (-1200, -1150, -900),
            "EBITDA": (900, 500, 200),
            "Depreciation and amortisation": (-500, -500, -480),
            "Operating result (EBIT)": (400, 0, -280),
            "Interest expense": (-180, -210, -260),
            "Result before taxes": (220, -210, -540),
            "Income taxes": (-60, 0, 0),
            "Net income": (160, -210, -540),
        },
        "assets": {
            "Fixed assets": (3200, 3100, 2950),
            "Inventory": (3100, 3400, 3700),
            "Trade receivables": (1700, 2190, 2400),
            "Cash": (500, 300, 200),
            "Total assets": (8500, 8990, 9250),
        },
        "liabilities": {
            "Equity": (2600, 2390, 1850),
            "Bank loans, due within a year": (1500, 1900, 2400),
            "Bank loans, due after a year": (2200, 2300, 2400),
            "Trade payables": (1900, 2100, 2300),
            "Other liabilities": (300, 300, 300),
            "Total equity and liabilities": (8500, 8990, 9250),
        },
        "cash_flow": {
            "Cash flow from operations": (600, 150, -250),
            "Capital expenditure": (-300, -200, -100),
            "Loan repayments": (-400, -450, -500),
        },
        "notes": {
            2023: "Two stores closed in Genoa. No non-recurring items.",
            2024: "Inventory includes 600 of collections from previous seasons.",
            2025: (
                "Inventory includes 1,100 of collections from previous seasons. Short-term "
                "bank lines renewed until June 2026."
            ),
        },
    },
    "verdeblu-logistica": {
        "name": "Verdeblu Logistica Srl",
        "about": "Road freight and warehousing, Ravenna",
        "income": {
            "Revenue": (12000, 12600, 12900),
            "Other income": (0, 0, 1500),
            "Cost of goods sold": (-8400, -8900, -9200),
            "Personnel costs": (-1900, -2000, -2100),
            "Other operating costs": (-700, -750, -800),
            "EBITDA": (1000, 950, 2300),
            "Depreciation and amortisation": (-400, -420, -430),
            "Operating result (EBIT)": (600, 530, 1870),
            "Interest expense": (-150, -160, -170),
            "Result before taxes": (450, 370, 1700),
            "Income taxes": (-110, -90, -410),
            "Net income": (340, 280, 1290),
        },
        "assets": {
            "Fixed assets": (6300, 6450, 5100),
            "Inventory": (200, 200, 200),
            "Trade receivables": (3000, 3300, 4100),
            "Cash": (400, 350, 900),
            "Total assets": (9900, 10300, 10300),
        },
        "liabilities": {
            "Equity": (3100, 3300, 4400),
            "Bank loans, due within a year": (1100, 1200, 900),
            "Bank loans, due after a year": (3500, 3500, 2600),
            "Trade payables": (1800, 1900, 2000),
            "Other liabilities": (400, 400, 400),
            "Total equity and liabilities": (9900, 10300, 10300),
        },
        "cash_flow": {
            "Cash flow from operations": (800, 700, 450),
            "Capital expenditure": (-500, -570, -280),
            "Loan repayments": (-500, -550, -1200),
        },
        "notes": {
            2023: "No non-recurring items.",
            2024: "No non-recurring items. Two customers account for 41% of revenue.",
            2025: (
                "Other income is the gain of 1,500 on the sale of the Lugo warehouse, which "
                "will not recur; the proceeds, 2,600, repaid part of the bank loans early. "
                "Two customers account for 44% of revenue."
            ),
        },
    },
}


def _check(client: dict) -> None:
    """The statements must add up, or the agents would be judged on our typos."""
    for i, year in enumerate(YEARS):
        income = {k: v[i] for k, v in client["income"].items()}
        operating = sum(
            income[k]
            for k in (
                "Revenue",
                "Other income",
                "Cost of goods sold",
                "Personnel costs",
                "Other operating costs",
            )
        )
        assert operating == income["EBITDA"], (client["name"], year, "EBITDA")
        ebit = income["EBITDA"] + income["Depreciation and amortisation"]
        assert ebit == income["Operating result (EBIT)"], (client["name"], year, "EBIT")
        before_tax = ebit + income["Interest expense"]
        assert before_tax == income["Result before taxes"], (client["name"], year, "taxes")
        net = before_tax + income["Income taxes"]
        assert net == income["Net income"], (client["name"], year, "net income")
        assets = sum(v[i] for k, v in client["assets"].items() if k != "Total assets")
        assert assets == client["assets"]["Total assets"][i], (client["name"], year, "assets")
        liabilities = sum(
            v[i] for k, v in client["liabilities"].items() if k != "Total equity and liabilities"
        )
        assert liabilities == assets, (client["name"], year, "balance")


def _write(folder: Path, client: dict, i: int) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    year = YEARS[i]
    styles = getSampleStyleSheet()
    story = [
        Paragraph(f"{client['name']}: financial statements {year}", styles["Title"]),
        Paragraph(client["about"], styles["Normal"]),
        Paragraph(f"<i>{NOTICE}</i>", styles["Normal"]),
        Paragraph(
            f"Amounts in thousands of euros. Comparative figures for {year - 1}.", styles["Normal"]
        ),
        Spacer(1, 12),
    ]
    for title, section in (
        ("Income statement", "income"),
        ("Balance sheet: assets", "assets"),
        ("Balance sheet: equity and liabilities", "liabilities"),
        ("Cash flow", "cash_flow"),
    ):
        rows = [["", str(year), str(year - 1) if i > 0 else ""]]
        for label, values in client[section].items():
            rows.append([label, f"{values[i]:,}", f"{values[i - 1]:,}" if i > 0 else "n/a"])
        table = Table(rows, colWidths=[260, 90, 90])
        table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.grey),
                ]
            )
        )
        story += [Paragraph(title, styles["Heading2"]), table, Spacer(1, 8)]
    story += [
        Paragraph("Notes", styles["Heading2"]),
        Paragraph(client["notes"][year], styles["Normal"]),
    ]
    SimpleDocTemplate(str(folder / f"financial-statements-{year}.pdf"), pagesize=A4).build(story)


def main() -> None:
    for slug, client in CLIENTS.items():
        _check(client)
        folder = HERE / "clients" / slug
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(len(YEARS)):
            _write(folder, client, i)
        print(f"{client['name']}: {len(YEARS)} statements in clients/{slug}/")


if __name__ == "__main__":
    main()
