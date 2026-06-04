from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"


def ensure_output_dirs() -> None:
    """Create output folders used by notebooks and scripts."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV and treat Diabetes dataset question marks as missing values."""
    return pd.read_csv(path, na_values=["?"])


def save_table(df: pd.DataFrame, filename: str) -> Path:
    ensure_output_dirs()
    output_path = TABLES_DIR / filename
    df.to_csv(output_path, index=False)
    return output_path
