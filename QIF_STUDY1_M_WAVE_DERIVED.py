"""M-wave derived outcomes for Study 1 QIF reliability analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

import pandas as pd

from QIF_STUDY1_MVIC_DERIVED import (
    ID_COLS,
    MVIC_METRIC_LABELS,
    MVIC_METRICS,
    compute_mvic_change_metrics,
    mvic_change_metrics_to_long,
    mvic_feature_inventory,
)


M_WAVE_COMPLETE_KEY = "MERGED_M_wave_complete_results_with_full_metrics"
M_WAVE_SUMMARY_KEY = "MERGED_M_wave_fatigue_summary"

M_WAVE_DEFAULT_VARIABLES = [
    "Proximal_Amplitude_First (mV)",
    "Proximal_Amplitude_Second (mV)",
    "Proximal_AUC_First",
    "Proximal_AUC_Second",
    "Proximal_Amplitude_Full (mV)",
    "Proximal_AUC_Full",
    "Distal_Amplitude_First (mV)",
    "Distal_Amplitude_Second (mV)",
    "Distal_AUC_First",
    "Distal_AUC_Second",
    "Distal_Amplitude_Full (mV)",
    "Distal_AUC_Full",
    "Bipolar_Amplitude_First (mV)",
    "Bipolar_Amplitude_Second (mV)",
    "Bipolar_AUC_First",
    "Bipolar_AUC_Second",
    "Bipolar_Amplitude_Full (mV)",
    "Bipolar_AUC_Full",
]

M_WAVE_SUMMARY_METRICS = {
    "Baseline_Value": ("Baseline", "Baseline"),
    "Last_Value": ("Final", "Last"),
    "%change baseline\u2192last": ("Pct_Change", "Percent Change"),
    "%change max\u2192last": ("Pct_Change_Max_Last", "Percent Change Max to Last"),
    "%change second_last\u2192last": ("Pct_Change_Last2", "Percent Change Last 2"),
    "Slope_Baseline_to_Last_perSet": ("Slope", "Linear Trend"),
}


def _available_id_cols(df: pd.DataFrame) -> list[str]:
    return [col for col in ID_COLS if col in df.columns]


def _base_metadata(row: pd.Series, id_cols: Sequence[str]) -> dict:
    return {col: row[col] for col in id_cols if col in row.index}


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


def _normalise_summary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise arrow encodings seen after Windows/Excel round trips."""
    out = df.copy()
    out.columns = [
        str(col).replace("\u00e2\u2020\u2019", "\u2192").replace("â†’", "\u2192")
        for col in out.columns
    ]
    return out


def m_wave_fatigue_summary_to_long(
    m_wave_fatigue_summary: pd.DataFrame,
    *,
    source_table: str = "QIF_M_wave_fatigue_summary",
    summary_metrics: Optional[Mapping[str, tuple[str, str]]] = None,
) -> pd.DataFrame:
    """Convert analyser M-wave fatigue-summary rows to tidy reliability features."""
    if m_wave_fatigue_summary.empty:
        return pd.DataFrame()

    df = _normalise_summary_columns(m_wave_fatigue_summary)
    if "Metric" not in df.columns:
        raise KeyError("M-wave fatigue summary must contain a 'Metric' column.")

    summary_metrics = summary_metrics or M_WAVE_SUMMARY_METRICS
    id_cols = _available_id_cols(df)
    rows: list[dict] = []

    for _, row in df.iterrows():
        variable = row.get("Metric")
        if pd.isna(variable):
            continue
        variable = str(variable)
        for column, (metric, metric_label) in summary_metrics.items():
            if column not in row.index:
                continue
            value = pd.to_numeric(row[column], errors="coerce")
            if pd.isna(value):
                continue
            feature = f"{variable} {metric_label}"
            out = _base_metadata(row, id_cols)
            out.update(
                {
                    "source_table": source_table,
                    "variable": variable,
                    "metric": metric,
                    "metric_label": metric_label,
                    "feature": feature,
                    "feature_key": _make_feature_key(source_table, feature),
                    "value": float(value),
                }
            )
            rows.append(out)

    return pd.DataFrame(rows)


def build_m_wave_features(
    dfs: Mapping[str, pd.DataFrame],
    *,
    variables: Optional[Sequence[str]] = None,
    metrics: Optional[Sequence[str]] = None,
    include_computed_change_metrics: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build M-wave descriptors from the set-level table only.

    The default reliability workflow intentionally ignores MERGED_M_wave_fatigue_summary
    so M-wave fatigue descriptors are computed consistently with MVDC/MVIC/NMA torque.
    """
    variables = list(variables or M_WAVE_DEFAULT_VARIABLES)
    metrics = list(metrics or MVIC_METRICS)

    if not include_computed_change_metrics:
        return pd.DataFrame(), pd.DataFrame()

    if M_WAVE_COMPLETE_KEY not in dfs:
        raise KeyError(f"Missing dataframe: {M_WAVE_COMPLETE_KEY}")

    change_metrics = compute_mvic_change_metrics(
        dfs[M_WAVE_COMPLETE_KEY],
        set_col="Set",
        variables=variables,
    )
    long_features = mvic_change_metrics_to_long(
        change_metrics,
        source_table="QIF_M_wave_change_metrics",
        metrics=metrics,
    )
    if not long_features.empty:
        long_features = long_features.dropna(subset=["value"]).reset_index(drop=True)

    return change_metrics, long_features


def m_wave_feature_inventory(m_wave_long: pd.DataFrame) -> pd.DataFrame:
    """Summarise M-wave feature coverage by source, variable, metric, and visit."""
    return mvic_feature_inventory(m_wave_long)


def save_m_wave_outputs(
    m_wave_change_metrics: pd.DataFrame,
    m_wave_long: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str = "m_wave",
) -> None:
    """Save M-wave computed descriptors, long features, and inventory."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    change_path = out_dir / f"{prefix}_change_metrics.csv"
    long_path = out_dir / f"{prefix}_features_long.csv"
    inventory_path = out_dir / f"{prefix}_feature_inventory.csv"

    m_wave_change_metrics.to_csv(change_path, index=False)
    m_wave_long.to_csv(long_path, index=False)
    m_wave_feature_inventory(m_wave_long).to_csv(inventory_path, index=False)

    print(f"Saved M-wave change metrics: {change_path}")
    print(f"Saved M-wave long features: {long_path}")
    print(f"Saved M-wave feature inventory: {inventory_path}")
