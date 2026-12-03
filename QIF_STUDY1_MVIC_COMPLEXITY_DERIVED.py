"""MVIC torque-complexity outcomes for Study 1 QIF reliability analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

import pandas as pd

import QIF_STUDY1_MVIC_DERIVED as mvic_base


MVIC_COMPLEXITY_DEFAULT_VARIABLES = [
    "Least Variable CV",
    "Approximate Entropy",
    "Sample Entropy",
    "DFA Alpha",
    "Hurst Exponent",
]

SOURCE_TABLE = "QIF_MVIC_complexity_pre_stim_change_metrics"


def compute_mvic_complexity_change_metrics(
    merged_mvic_complexity_results: pd.DataFrame,
    *,
    set_col: str = "MVIC Set",
    variables: Optional[Sequence[str]] = None,
    baseline_set_value: float = 0,
) -> pd.DataFrame:
    """Compute within-test MVIC complexity change metrics per participant and visit."""
    return mvic_base.compute_mvic_change_metrics(
        merged_mvic_complexity_results,
        set_col=set_col,
        variables=variables or MVIC_COMPLEXITY_DEFAULT_VARIABLES,
        baseline_set_value=baseline_set_value,
    )


def mvic_complexity_change_metrics_to_long(
    mvic_complexity_change_metrics: pd.DataFrame,
    *,
    source_table: str = SOURCE_TABLE,
    metrics: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Convert MVIC complexity change metrics to tidy long reliability format."""
    return mvic_base.mvic_change_metrics_to_long(
        mvic_complexity_change_metrics,
        source_table=source_table,
        metrics=metrics,
    )


def build_mvic_complexity_features(
    dfs: Mapping[str, pd.DataFrame],
    *,
    variables: Optional[Sequence[str]] = None,
    metrics: Optional[Sequence[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build MVIC complexity change metrics and tidy long reliability features."""
    key = "MERGED_QIF_MVIC_complexity_pre_stim_results_full"
    if key not in dfs:
        raise KeyError(f"Missing dataframe: {key}")

    change_metrics = compute_mvic_complexity_change_metrics(
        dfs[key],
        variables=variables,
    )
    long_features = mvic_complexity_change_metrics_to_long(
        change_metrics,
        metrics=metrics,
    )
    if not long_features.empty:
        long_features = long_features.dropna(subset=["value"]).reset_index(drop=True)
    return change_metrics, long_features


def mvic_complexity_feature_inventory(mvic_complexity_long: pd.DataFrame) -> pd.DataFrame:
    """Summarise MVIC complexity feature coverage by variable, metric, and visit."""
    return mvic_base.mvic_feature_inventory(mvic_complexity_long)


def save_mvic_complexity_outputs(
    mvic_complexity_change_metrics: pd.DataFrame,
    mvic_complexity_long: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str = "mvic_complexity",
) -> None:
    """Save MVIC complexity change metrics, long features, and feature inventory."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    change_path = out_dir / f"{prefix}_change_metrics.csv"
    long_path = out_dir / f"{prefix}_features_long.csv"
    inventory_path = out_dir / f"{prefix}_feature_inventory.csv"

    mvic_complexity_change_metrics.to_csv(change_path, index=False)
    mvic_complexity_long.to_csv(long_path, index=False)
    mvic_complexity_feature_inventory(mvic_complexity_long).to_csv(
        inventory_path,
        index=False,
    )

    print(f"Saved MVIC complexity change metrics: {change_path}")
    print(f"Saved MVIC complexity long features: {long_path}")
    print(f"Saved MVIC complexity feature inventory: {inventory_path}")
