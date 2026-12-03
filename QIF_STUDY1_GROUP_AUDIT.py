"""Audit helpers for the Study 1 QIF group-analysis notebook."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd


def dataframe_inventory(dfs: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarise dataframe names, dimensions, and key identifier coverage."""
    rows = []
    for name, df in sorted(dfs.items()):
        row = {
            "dataframe": name,
            "rows": len(df),
            "columns": df.shape[1],
            "empty": df.empty,
            "participants": df["name_code"].nunique() if "name_code" in df.columns else None,
            "visits": sorted(df["visit"].dropna().unique().tolist())
            if "visit" in df.columns
            else None,
            "sex_counts": df.drop_duplicates("name_code")["sex"].value_counts().to_dict()
            if {"name_code", "sex"}.issubset(df.columns)
            else None,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def merged_dataframe_inventory(dfs: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Return inventory for the MERGED_* outputs only."""
    merged = {name: df for name, df in dfs.items() if name.startswith("MERGED_")}
    return dataframe_inventory(merged)


def visit_balance(dfs: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Check participant coverage by visit for each MERGED_* dataframe."""
    rows = []
    for name, df in sorted(dfs.items()):
        if not name.startswith("MERGED_") or df.empty:
            continue
        if not {"visit", "name_code"}.issubset(df.columns):
            continue
        counts = (
            df.drop_duplicates(["visit", "name_code"])
            .groupby("visit")["name_code"]
            .nunique()
            .to_dict()
        )
        rows.append(
            {
                "dataframe": name,
                "V1_participants": counts.get("V1", 0),
                "V2_participants": counts.get("V2", 0),
                "balanced_26x2": counts.get("V1", 0) == 26
                and counts.get("V2", 0) == 26,
            }
        )
    return pd.DataFrame(rows)


def sex_balance(dfs: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Check male/female coverage by visit for each MERGED_* dataframe."""
    rows = []
    for name, df in sorted(dfs.items()):
        if not name.startswith("MERGED_") or df.empty:
            continue
        if not {"visit", "name_code", "sex"}.issubset(df.columns):
            continue
        coverage = (
            df.drop_duplicates(["visit", "name_code"])
            .groupby(["visit", "sex"])["name_code"]
            .nunique()
            .unstack(fill_value=0)
        )
        rows.append(
            {
                "dataframe": name,
                "V1_F": int(coverage.loc["V1", "F"]) if "V1" in coverage.index and "F" in coverage.columns else 0,
                "V1_M": int(coverage.loc["V1", "M"]) if "V1" in coverage.index and "M" in coverage.columns else 0,
                "V2_F": int(coverage.loc["V2", "F"]) if "V2" in coverage.index and "F" in coverage.columns else 0,
                "V2_M": int(coverage.loc["V2", "M"]) if "V2" in coverage.index and "M" in coverage.columns else 0,
            }
        )
    return pd.DataFrame(rows)


def empty_dataframes(dfs: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """List any dataframe that was created but contains no rows."""
    inventory = dataframe_inventory(dfs)
    return inventory[inventory["empty"]].reset_index(drop=True)


def import_audit_issues(import_audit: pd.DataFrame) -> pd.DataFrame:
    """Return only problematic rows from the importer audit table."""
    if import_audit.empty:
        return import_audit.copy()
    missing = import_audit["missing_requested_columns"].fillna("").ne("[]")
    missing &= import_audit["missing_requested_columns"].fillna("").ne("")
    errors = import_audit["error"].fillna("").ne("")
    missing_files = ~import_audit["exists"].astype(bool)
    unreadable = ~import_audit["read_ok"].astype(bool)
    mask = missing | errors | missing_files | unreadable
    return import_audit.loc[mask].reset_index(drop=True)


def save_audit_tables(
    output_dir: str | Path,
    *,
    dataframe_inventory_df: pd.DataFrame,
    visit_balance_df: pd.DataFrame,
    sex_balance_df: pd.DataFrame,
    import_audit_issues_df: pd.DataFrame,
) -> None:
    """Save notebook audit tables alongside group-analysis outputs."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataframe_inventory_df.to_csv(out_dir / "dataframe_inventory.csv", index=False)
    visit_balance_df.to_csv(out_dir / "visit_balance.csv", index=False)
    sex_balance_df.to_csv(out_dir / "sex_balance.csv", index=False)
    import_audit_issues_df.to_csv(out_dir / "import_audit_issues.csv", index=False)

