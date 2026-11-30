"""
Check that the training table contains only real demand data.

Rows dated on/after REAL_DATA_CUTOFF were once produced by gap-fill scripts (since
removed; see utils/replace_fabricated_demand.py). This script compares every
`source == "Total"` row of data/processed/feature_engineered_dataset.csv from that
date on against data/daily_energy_met_MU.csv, which holds values parsed from the
Grid-India daily PSP reports, and exits non-zero if any value differs or has no
real counterpart.

Run from the project root:
    python -m scripts.verify_training_provenance
"""

import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAINING_PATH = ROOT_DIR / "data" / "processed" / "feature_engineered_dataset.csv"
REAL_PATH = ROOT_DIR / "data" / "daily_energy_met_MU.csv"

REAL_DATA_CUTOFF = pd.Timestamp("2024-04-29")
TOLERANCE_MU = 0.05
# The training table and the PSP-derived file name these states differently.
STATE_ALIASES = {"NCT of Delhi": "Delhi"}


def load_training_rows() -> pd.DataFrame:
    cols = ["date", "states", "source", "energy met (mu)"]
    df = pd.read_csv(TRAINING_PATH, usecols=cols, parse_dates=["date"])
    df = df[(df["source"] == "Total") & (df["date"] >= REAL_DATA_CUTOFF)]
    return df.assign(states=df["states"].replace(STATE_ALIASES))


def load_real_rows() -> pd.DataFrame:
    wide = pd.read_csv(REAL_PATH, parse_dates=["Date"])
    long = wide.melt(id_vars="Date", var_name="states", value_name="real_mu")
    return long.rename(columns={"Date": "date"}).dropna(subset=["real_mu"])


def main() -> int:
    for path in (TRAINING_PATH, REAL_PATH):
        if not path.exists():
            print(f"Missing {path.relative_to(ROOT_DIR)}; cannot check provenance.")
            return 2

    real = load_real_rows().drop_duplicates(subset=["date", "states"], keep="last")
    merged = load_training_rows().merge(real, on=["date", "states"], how="left", validate="many_to_one")
    unmatched = merged["real_mu"].isna() | merged["energy met (mu)"].isna()
    differs = ~unmatched & ((merged["energy met (mu)"] - merged["real_mu"]).abs() > TOLERANCE_MU)

    print(f"Training rows on/after {REAL_DATA_CUTOFF.date()}: {len(merged):,} "
          f"({merged['date'].min().date()} to {merged['date'].max().date()})")
    print(f"  equal to real PSP value: {(~unmatched & ~differs).sum():,}")
    print(f"  differ from real value:  {differs.sum():,}")
    print(f"  no real value to compare: {unmatched.sum():,}")

    if differs.any() or unmatched.any():
        bad = merged[differs | unmatched][["date", "states", "energy met (mu)", "real_mu"]]
        print("\nFAIL: rows not backed by real data (first 10):")
        print(bad.head(10).to_string(index=False))
        return 1
    print("\nPASS: every post-cutoff training row matches real Grid-India PSP data.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
