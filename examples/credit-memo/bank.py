"""The bank's side: who the clients are, their statements and ratios, submitting a memo.

The financial statements are PDFs in ``clients/<client>/``. ``analyse_statements`` reads them
on this machine and computes the ratios in code, every year in one call: the model never
copies a figure nor does a sum. What stays with the model is the judgement: which figures to
stand on (a one-off gain, described in the notes) and what the memo recommends. Fictional data.
"""

import re
from datetime import date
from pathlib import Path

HERE = Path(__file__).parent
MEMOS = HERE / "memos"

CLIENTS = {
    "Officine Brambati Srl": {
        "folder": "officine-brambati",
        "sector": "Machined components for agricultural machinery",
        "client_since": 2009,
        "existing_lines": [
            {
                "type": "medium-term loan",
                "amount": 3000,
                "outstanding": 1800,
                "maturity": "2028-06",
            },
            {"type": "overdraft", "amount": 500, "used": 120},
        ],
        "repayment_history": "always on time",
    },
    "Lumen Retail Srl": {
        "folder": "lumen-retail",
        "sector": "Home lighting retail",
        "client_since": 2016,
        "existing_lines": [
            {"type": "short-term line", "amount": 1000, "used": 960},
            {"type": "medium-term loan", "amount": 1500, "outstanding": 900, "maturity": "2027-12"},
        ],
        "repayment_history": "two instalments paid 30 to 45 days late in 2025",
    },
    "Verdeblu Logistica Srl": {
        "folder": "verdeblu-logistica",
        "sector": "Road freight and warehousing",
        "client_since": 2014,
        "existing_lines": [
            {
                "type": "medium-term loan",
                "amount": 2500,
                "outstanding": 1100,
                "maturity": "2027-03",
            },
        ],
        "repayment_history": "always on time",
    },
}


def _key(name: str) -> str:
    folded = re.sub(r"[^a-z0-9]+", " ", name.lower())
    return " ".join(w for w in folded.split() if w not in ("srl", "spa", "s", "r", "l"))


def get_client(name: str) -> dict | str:
    """Look up a client of the bank: sector, how long they have been a client, the credit
    lines they already have (in thousands of euros) and how they repaid, and the folder
    of their financial statements under clients/."""
    for client, record in CLIENTS.items():
        if _key(name) and _key(name) in _key(client):
            return {"name": client, **record}
    known = ", ".join(CLIENTS)
    return f"No client called {name!r}. The clients are: {known}."


# The lines of the statements' tables the ratios need, and the figure each one gives.
LINES = {
    "Revenue": "revenue",
    "Other income": "other_income",
    "EBITDA": "ebitda",
    "Interest expense": "interest_expense",
    "Net income": "net_income",
    "Total assets": "total_assets",
    "Equity": "equity",
    "Bank loans, due within a year": "bank_loans",
    "Bank loans, due after a year": "bank_loans",
    "Cash": "cash",
    "Cash flow from operations": "cash_flow_from_operations",
    "Loan repayments": "loan_repayments",
}


def _read_year(pdf: Path) -> dict:
    """One year's figures and notes, from its PDF converted on this machine.

    The figures are read from the tables by their labels, the year's own column only. This
    works because the example's statements all have one layout: a bank reads statements of
    every shape through a spreading system that does this part.
    """
    from domyn.agents.core.documents import extract_text

    text = extract_text(pdf).text
    figures: dict = {"year": int(pdf.stem.rsplit("-", 1)[1])}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        # By the start of the label, the longest that fits: the conversion sometimes runs
        # the next section's title into a row ("Total assets Balance sheet: …"), and
        # "Cash" must not take "Cash flow from operations".
        label = max((k for k in LINES if cells[0].startswith(k)), key=len, default=None)
        if label is not None:
            value = float(cells[1].replace(",", "")) if cells[1] not in ("", "n/a") else 0.0
            figures[LINES[label]] = figures.get(LINES[label], 0.0) + value
    notes = text.split("# Notes", 1)[1].strip() if "# Notes" in text else ""
    figures["notes"] = notes
    return figures


def analyse_statements(client: str) -> dict | str:
    """Read a client's financial statements, every year, and compute the credit ratios.

    The PDFs are read on this machine and the ratios computed by code. Returns each year's
    figures (thousands of euros) and notes, and the ratios twice: as the statements report
    them, and without "other income", in case the notes say it will not recur. Decide from
    the notes which ones the memo stands on, and say so in the memo.
    """
    record = get_client(client)
    if isinstance(record, str):
        return record
    pdfs = sorted((HERE / "clients" / record["folder"]).glob("financial-statements-*.pdf"))
    if not pdfs:
        return f"No financial statements for {record['name']}."
    years = [_read_year(pdf) for pdf in pdfs]
    for y in years:
        missing = sorted(set(LINES.values()) - set(y))
        if missing:  # better no ratios than ratios on a figure that was not read
            return f"Could not read {', '.join(missing)} in the {y['year']} statements."

    def ratios(without_other_income: bool) -> list[dict]:
        out, previous = [], 0.0
        for y in years:
            one_off = y.get("other_income", 0.0) if without_other_income else 0.0
            out.append(_ratios({**y, "non_recurring_income": one_off}, previous))
            previous = y["revenue"]
        return out

    result: dict = {
        "client": record["name"],
        "years": years,
        "ratios_as_reported": ratios(False),
    }
    other = [y for y in years if y.get("other_income")]
    if other:
        result["ratios_without_other_income"] = ratios(True)
        result["to_decide"] = (
            "Other income in "
            + ", ".join(f"{y['year']} ({y['other_income']:,.0f})" for y in other)
            + ": read that year's notes and choose which ratios the memo uses."
        )
    return result


def _ratios(figures: dict, previous_revenue: float) -> dict:
    revenue = float(figures["revenue"])
    interest = abs(float(figures["interest_expense"]))
    repayments = abs(float(figures["loan_repayments"]))
    adjusted_ebitda = float(figures["ebitda"]) - float(figures.get("non_recurring_income", 0))
    bank_loans = float(figures["bank_loans"])
    equity = float(figures["equity"])
    net_debt = bank_loans - float(figures["cash"])

    def ratio(a: float, b: float) -> float | None:
        return round(a / b, 2) if b else None

    return {
        "year": int(figures["year"]),
        "adjusted_ebitda": adjusted_ebitda,
        "ebitda_margin_pct": ratio(100 * adjusted_ebitda, revenue),
        "revenue_growth_pct": (
            ratio(100 * (revenue - previous_revenue), previous_revenue)
            if previous_revenue
            else None
        ),
        "net_debt": net_debt,
        "net_debt_to_ebitda": ratio(net_debt, adjusted_ebitda) if adjusted_ebitda > 0 else None,
        "interest_cover": ratio(adjusted_ebitda, interest),
        "debt_service_cover": ratio(
            float(figures["cash_flow_from_operations"]), interest + repayments
        ),
        "equity_ratio_pct": ratio(100 * equity, float(figures["total_assets"])),
        "debt_to_equity": ratio(bank_loans, equity),
        "net_margin_pct": ratio(100 * float(figures["net_income"]), revenue),
        "notes": (
            "net_debt_to_ebitda is None when adjusted EBITDA is zero or negative: the debt "
            "cannot be repaid from operations at all."
            if adjusted_ebitda <= 0
            else ""
        ),
    }


def submit_memo(client: str, amount: float, recommendation: str, memo: str) -> str:
    """Submit the credit memo to the credit committee, once the relationship manager has
    confirmed it in the chat. ``amount`` is the credit asked for, in thousands of euros;
    ``recommendation`` is favourable, favourable_with_conditions or unfavourable; ``memo``
    is the memo itself, in markdown."""
    choices = ("favourable", "favourable_with_conditions", "unfavourable")
    if recommendation not in choices:
        return f"Unknown recommendation {recommendation!r}: use one of {', '.join(choices)}."
    MEMOS.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", client.lower()).strip("-")
    path = MEMOS / f"{slug}.md"
    header = (
        f"# Credit memo: {client}\n\n"
        f"- Date: {date.today().isoformat()}\n"
        f"- Credit asked: {amount:,.0f} thousand EUR\n"
        f"- Recommendation: **{recommendation.replace('_', ' ')}**\n\n"
    )
    path.write_text(header + memo.strip() + "\n", encoding="utf-8")
    return f"Submitted to the credit committee: memos/{path.name}."
