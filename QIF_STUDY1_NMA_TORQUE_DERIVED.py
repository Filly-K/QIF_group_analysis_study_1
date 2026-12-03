"""NMA twitch-torque derived outcomes for Study 1 QIF reliability analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

import pandas as pd

from QIF_STUDY1_MVIC_DERIVED import (
    MVIC_METRICS,
    compute_mvic_change_metrics,
    mvic_change_metrics_to_long,
    mvic_feature_inventory,
)


NMA_TORQUE_SOURCES = {
    "MERGED_UT_results_full": {
        "source_table": "QIF_UT_torque_change_metrics",
        "variables": [
            "UT Torque (Nm)",
        ],
        "labels": {
            "UT Torque (Nm)": "Unpotentiated Twitch Torque (Nm)",
        },
    },
    "MERGED_QIF_db_10_db_100_results": {
        "source_table": "QIF_db10_db100_torque_change_metrics",
        "variables": [
            "Db_10 Torque (Nm)",
            "Db_100 Torque (Nm)",
            "Db10:Db100",
        ],
        "labels": {
            "Db_10 Torque (Nm)": "Doublet 10 Hz Torque (Nm)",
            "Db_100 Torque (Nm)": "Doublet 100 Hz Torque (Nm)",
            "Db10:Db100": "Doublet 10:100 Ratio",
        },
    },
    "MERGED_QIF_Qtp_results": {
        "source_table": "QIF_Qtp_torque_change_metrics",
        "variables": [
            "Qtp Torque (Nm)",
        ],
        "labels": {
            "Qtp Torque (Nm)": "Potentiated Twitch Torque (Nm)",
        },
    },
}


def _replace_variable_labels(
    df: pd.DataFrame,
    labels: Mapping[str, str],
) -> pd.DataFrame:
    """Swap raw analyser column names for manuscript-readable variable labels."""
    if df.empty or not labels:
        return df

    out = df.copy()
    if "Variable" in out.columns:
        out["Variable"] = out["Variable"].replace(labels)
    if "variable" in out.columns:
        out["variable"] = out["variable"].replace(labels)
    if "feature" in out.columns and {"variable", "metric_label"}.issubset(out.columns):
        out["feature"] = out["variable"].astype(str) + " " + out["metric_label"].astype(str)
    if "feature_key" in out.columns and {"source_table", "feature"}.issubset(out.columns):
        out["feature_key"] = out.apply(
            lambda row: _make_feature_key(str(row["source_table"]), str(row["feature"])),
            axis=1,
        )
    return out


def _make_feature_key(source_table: str, feature_label: str) -> str:
    clean = (
        str(feature_label)
        .replace(" ", "_")
        .replace("/", "_per_")
        .replace("%", "pct")
        .replace(":", "_to_")
        .replace("(", "")
        .replace(")", "")
    )
    while "__" in clean:
        clean = clean.replace("__", "_")
    return f"{source_table}__{clean}"


def build_nma_torque_features(
    dfs: Mapping[str, pd.DataFrame],
    *,
    metrics: Optional[Sequence[str]] = None,
    source_config: Optional[Mapping[str, Mapping[str, object]]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build NMA twitch-torque change metrics and tidy reliability features."""
    source_config = source_config or NMA_TORQUE_SOURCES
    metrics = list(metrics or MVIC_METRICS)

    change_tables: list[pd.DataFrame] = []
    long_tables: list[pd.DataFrame] = []

    for df_key, config in source_config.items():
        if df_key not in dfs:
            raise KeyError(f"Missing dataframe: {df_key}")

        source_table = str(config["source_table"])
        variables = list(config["variables"])  # type: ignore[arg-type]
        labels = dict(config.get("labels", {}))  # type: ignore[union-attr]

        change = compute_mvic_change_metrics(
            dfs[df_key],
            variables=variables,
        )
        if not change.empty:
            change.insert(0, "nma_source", source_table)
            change = _replace_variable_labels(change, labels)
            change_tables.append(change)

        long = mvic_change_metrics_to_long(
            change,
            source_table=source_table,
            metrics=metrics,
        )
        long = _replace_variable_labels(long, labels)
        if not long.empty:
            long = long.dropna(subset=["value"]).reset_index(drop=True)
            long_tables.append(long)

    all_change = (
        pd.concat(change_tables, ignore_index=True, sort=False)
        if change_tables
        else pd.DataFrame()
    )
    all_long = (
        pd.concat(long_tables, ignore_index=True, sort=False)
        if long_tables
        else pd.DataFrame()
    )
    return all_change, all_long


def nma_torque_feature_inventory(nma_torque_long: pd.DataFrame) -> pd.DataFrame:
    """Summarise NMA twitch-torque feature coverage by source, variable, metric, and visit."""
    return mvic_feature_inventory(nma_torque_long)


def save_nma_torque_outputs(
    nma_torque_change_metrics: pd.DataFrame,
    nma_torque_long: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str = "nma_torque",
) -> None:
    """Save NMA twitch-torque change metrics, long features, and feature inventory."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    change_path = out_dir / f"{prefix}_change_metrics.csv"
    long_path = out_dir / f"{prefix}_features_long.csv"
    inventory_path = out_dir / f"{prefix}_feature_inventory.csv"

    nma_torque_change_metrics.to_csv(change_path, index=False)
    nma_torque_long.to_csv(long_path, index=False)
    nma_torque_feature_inventory(nma_torque_long).to_csv(inventory_path, index=False)

    print(f"Saved NMA torque change metrics: {change_path}")
    print(f"Saved NMA torque long features: {long_path}")
    print(f"Saved NMA torque feature inventory: {inventory_path}")
