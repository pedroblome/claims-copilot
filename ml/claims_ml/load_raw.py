"""Load the raw public datasets into Postgres (schema `raw`) exactly as delivered.

Every column is TEXT on purpose: the raw layer never fails on a bad value, and typing/cleaning
happens later in SQL views or feature code where it can be tested.

Usage (from the repo root):
    .venv/bin/python -m claims_ml.load_raw            # loads everything it finds
    .venv/bin/python -m claims_ml.load_raw --only fraud
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path

import psycopg
from psycopg import sql

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw"

# Synthea writes many CSVs; these are the ones the project uses.
SYNTHEA_TABLES = {
    "patients", "encounters", "conditions", "procedures", "medications",
    "claims", "claims_transactions", "payers", "providers", "organizations",
}


def dsn() -> str:
    return (
        f"host={os.getenv('POSTGRES_HOST', 'localhost')} "
        f"port={os.getenv('POSTGRES_PORT', '5433')} "
        f"dbname={os.getenv('POSTGRES_DB', 'claims')} "
        f"user={os.getenv('POSTGRES_USER', 'claims')} "
        f"password={os.getenv('POSTGRES_PASSWORD', 'claims_dev_only')}"
    )


def snake(name: str) -> str:
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name.strip())
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def fraud_table_name(path: Path) -> str | None:
    """Train_Inpatientdata-1542865627584.csv -> fraud_train_inpatient; Train-1542...csv -> fraud_train_labels."""
    m = re.match(r"(?i)^(train|test)(?:_(beneficiary|inpatient|outpatient)data)?-\d+\.csv$", path.name)
    if not m:
        return None
    split, kind = m.group(1).lower(), (m.group(2) or "labels").lower()
    return f"fraud_{split}_{kind}"


def discover(only: str | None) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    if only in (None, "fraud"):
        for p in sorted((RAW / "fraud").glob("*.csv")):
            if (t := fraud_table_name(p)):
                found.append((t, p))
    if only in (None, "synthea"):
        for p in sorted((RAW / "synthea" / "csv").glob("*.csv")):
            if p.stem.lower() in SYNTHEA_TABLES:
                found.append((f"synthea_{p.stem.lower()}", p))
    return found


def load(conn: psycopg.Connection, table: str, path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    cols = [snake(c) or f"col_{i}" for i, c in enumerate(header)]
    ident = sql.Identifier("raw", table)
    with conn.cursor() as cur:
        cur.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(ident))
        cur.execute(sql.SQL("CREATE TABLE {} ({})").format(
            ident, sql.SQL(", ").join(sql.SQL("{} TEXT").format(sql.Identifier(c)) for c in cols)))
        copy_stmt = sql.SQL("COPY {} FROM STDIN WITH (FORMAT csv, HEADER true)").format(ident)
        with path.open("rb") as f, cur.copy(copy_stmt) as copy:
            while chunk := f.read(1 << 20):
                copy.write(chunk)
        cur.execute(sql.SQL("SELECT count(*) FROM {}").format(ident))
        return cur.fetchone()[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["fraud", "synthea"])
    args = ap.parse_args()

    files = discover(args.only)
    if not files:
        print(f"No raw files found under {RAW}. Run the scripts in scripts/ first.", file=sys.stderr)
        return 1
    with psycopg.connect(dsn()) as conn:
        for table, path in files:
            n = load(conn, table, path)
            print(f"raw.{table:<32} {n:>9,} rows  <- {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
