"""Loading and summarising the sales data. All numbers come from Python (never the LLM)."""
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_sales() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "sales_data.csv", parse_dates=["date"])
    df["revenue"] = df.units_sold * df.unit_price
    df["waste_cost"] = df.units_wasted * df.unit_cost
    df["prod_cost"] = df.units_produced * df.unit_cost
    df["is_food"] = df["item"] != "latte"          # latte is made to order: zero waste by design
    return df


def waste_summary(df: pd.DataFrame) -> dict:
    """Waste metrics for food items only (everything except latte)."""
    f = df[df.is_food]
    days = max(df.date.nunique(), 1)
    return {
        "revenue_per_day": df.revenue.sum() / days,
        "waste_pct_units": 100 * f.units_wasted.sum() / max(f.units_produced.sum(), 1),
        "waste_cost_per_day": f.waste_cost.sum() / days,
        "waste_cost_annual": f.waste_cost.sum() / days * 365,
    }
