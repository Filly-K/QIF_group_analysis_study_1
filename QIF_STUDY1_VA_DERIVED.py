"""Voluntary activation (%VA) outcomes for Study 1 QIF reliability analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

import pandas as pd

import QIF_STUDY1_MVIC_DERIVED as mvic_base


VA_DEFAULT_VARIABLES = [
    "%VA_corrected",
]

SOURCE_TABLE = "QIF_VA_change_metrics"


def compute_va_change_metrics(
    merged_va_results: pd.DataFrame,
    *,
    set_col: str = "MVIC Set",
    variables: Optional[Sequence[str]] = None,
    baseline_set_value: float = 0,
) -> pd.DataFrame:
    """Compute within-test %VA change metrics per participant and visit."""
    return mvic_base.compute_mvic_change_metrics(
        merged_va_results,
        set_col=set_col,
        variables=variables or VA_DEFAULT_VARIABLES,
        baseline_set_value=baseline_set_value,
    )


def va_change_metrics_to_long(
    va_change_metrics: pd.DataFrame,
    *,
    source_table: str = SOURCE_TABLE,
    metrics: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Convert %VA change metrics to tidy long reliability format."""
    return mvic_base.mvic_change_metrics_to_long(
        va_change_metrics,
        source_table=source_table,
        metrics=metrics,
    )


def build_va_features(
    dfs: Mapping[str, pd.DataFrame],
    *,
    variables: Optional[Sequence[str]] = None,
    metrics: Optional[Sequence[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build %VA change metrics and tidy long reliability features."""
    key = "MERGED_QIF_%VA_results"
    if key not in dfs:
        raise KeyError(f"Missing dataframe: {key}")

    change_metrics = compute_va_change_metrics(
        dfs[key],
        variables=variables,
    )
    long_features = va_change_metrics_to_long(
        change_metrics,
        metrics=metrics,
    )
    if not long_features.empty:
        long_features = long_features.dropna(subset=["value"]).reset_index(drop=True)
    return change_metrics, long_features


def va_feature_inventory(va_long: pd.DataFrame) -> pd.DataFrame:
    """Summarise %VA feature coverage by variable, metric, and visit."""
    return mvic_base.mvic_feature_inventory(va_long)


def save_va_outputs(
    va_change_metrics: pd.DataFrame,
    va_long: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str = "va",
) -> None:
    """Save %VA change metrics, long features, and feature inventory."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    change_path = out_dir / f"{prefix}_change_metrics.csv"
    long_path = out_dir / f"{prefix}_features_long.csv"
    inventory_path = out_dir / f"{prefix}_feature_inventory.csv"

    va_change_metrics.to_csv(change_path, index=False)
    va_long.to_csv(long_path, index=False)
    va_feature_inventory(va_long).to_csv(inventory_path, index=False)

    print(f"Saved %VA change metrics: {change_path}")
    print(f"Saved %VA long features: {long_path}")
    print(f"Saved %VA feature inventory: {inventory_path}")
