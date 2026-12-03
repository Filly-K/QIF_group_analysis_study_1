"""Derived MVDC/MVIC EMG RMS outcomes for Study 1 QIF reliability."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd


ID_COLS = [
    "visit",
    "name_code",
    "sex",
    "age",
    "height",
    "weight",
    "background type",
]

COMPONENT_CONFIG = {
    "QIF_MVDC_EMG_RMS": {
        "df_key": "MERGED_QIF_MVDC_EMG_RMS_results_full",
        "set_col": "MVDC Set",
        "source_table": "QIF_MVDC_EMG_RMS",
        "source_label": "QIF MVDC EMG RMS",
    },
    "QIF_MVIC_EMG_RMS": {
        "df_key": "MERGED_QIF_MVIC_EMG_RMS_stim_results_full",
        "set_col": "MVIC Set",
        "source_table": "QIF_MVIC_EMG_RMS",
        "source_label": "QIF MVIC EMG RMS",
    },
}

DERIVED_METRICS = [
    "Baseline",
    "Last",
    "SecondLast",
    "Abs_Change",
    "Pct_Change",
    "Abs_Change_Last2",
    "Pct_Change_Last2",
]

METRIC_LABELS = {
    "Baseline": "Baseline",
    "Last": "Last",
    "SecondLast": "Second Last",
    "Abs_Change": "Absolute Change Baseline to Last",
    "Pct_Change": "Percent Change Baseline to Last",
    "Abs_Change_Last2": "Absolute Change Second Last to Last",
    "Pct_Change_Last2": "Percent Change Second Last to Last",
}

CHANNEL_TOKENS = {
    "proximal": "Proximal",
    "distal": "Distal",
    "bipolar": "Bipolar",
}


def _available_id_cols(df: pd.DataFrame) -> list[str]:
    return [column for column in ID_COLS if column in df.columns]


def _base_metadata(row: pd.Series, id_cols: Sequence[str]) -> dict:
    return {column: row[column] for column in id_cols if column in row.index}


def _make_feature_key(source_table: str, feature_label: str) -> str:
    clean = str(feature_label)
    replacements = {
        " ": "_",
        "/": "_per_",
        "%": "pct",
        "(": "",
        ")": "",
        "-": "_",
    }
    for old, new in replacements.items():
        clean = clean.replace(old, new)
    while "__" in clean:
        clean = clean.replace("__", "_")
    return f"{source_table}__{clean.strip('_')}"


def _display_variable(column: str) -> str:
    return " ".join(str(column).replace("_", " ").split())


def _set_label(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def available_rms_variables(
    df: pd.DataFrame,
    *,
    set_col: str,
    channels: Optional[Sequence[str]] = None,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
) -> list[str]:
    """Return numeric RMS columns, optionally filtered by channel or keyword."""
    variables = [
        column
        for column in df.columns
        if column != set_col
        and "rms" in str(column).lower()
        and pd.to_numeric(df[column], errors="coerce").notna().any()
    ]

    if channels:
        requested = {str(channel).strip().lower() for channel in channels}
        unknown = requested.difference(CHANNEL_TOKENS)
        if unknown:
            raise ValueError(
                f"Unknown EMG channel(s): {sorted(unknown)}. "
                f"Use one or more of: {sorted(CHANNEL_TOKENS)}"
            )
        variables = [
            column
            for column in variables
            if any(token in str(column).lower() for token in requested)
        ]

    if include_keywords:
        tokens = tuple(str(item).lower() for item in include_keywords)
        variables = [
            column for column in variables
            if any(token in str(column).lower() for token in tokens)
        ]

    if exclude_keywords:
        tokens = tuple(str(item).lower() for item in exclude_keywords)
        variables = [
            column for column in variables
            if not any(token in str(column).lower() for token in tokens)
        ]

    return variables


def compute_emg_mvc_metrics(
    merged_results: pd.DataFrame,
    *,
    set_col: str,
    variables: Optional[Sequence[str]] = None,
    channels: Optional[Sequence[str]] = None,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
    baseline_set_value: float = 0,
) -> pd.DataFrame:
    """Compute baseline and terminal EMG RMS metrics per visit and participant."""
    if set_col not in merged_results.columns:
        raise KeyError(f"Missing required column: {set_col}")

    selected_variables = list(variables or available_rms_variables(
        merged_results,
        set_col=set_col,
        channels=channels,
        include_keywords=include_keywords,
        exclude_keywords=exclude_keywords,
    ))
    if not selected_variables:
        raise ValueError(f"No numeric RMS columns were selected from {set_col} table.")

    missing = [column for column in selected_variables if column not in merged_results.columns]
    if missing:
        raise KeyError(f"Requested RMS columns are missing: {missing}")

    group_cols = [column for column in ["visit", "name_code"] if column in merged_results.columns]
    if len(group_cols) < 2:
        raise KeyError("MVC EMG results require visit and name_code columns.")

    id_cols = _available_id_cols(merged_results)
    rows: list[dict] = []

    for _, group in merged_results.groupby(group_cols, dropna=False):
        metadata = group.iloc[0]
        for variable in selected_variables:
            tmp = group[[set_col, variable]].copy()
            tmp[set_col] = pd.to_numeric(tmp[set_col], errors="coerce")
            tmp[variable] = pd.to_numeric(tmp[variable], errors="coerce")
            tmp = tmp.dropna(subset=[set_col, variable])
            if tmp.empty:
                continue

            # Average duplicate rows within a set before identifying terminal sets.
            tmp = tmp.groupby(set_col, as_index=False)[variable].mean().sort_values(set_col)
            sets = tmp[set_col].to_numpy(dtype=float)
            values = tmp[variable].to_numpy(dtype=float)
            baseline_rows = tmp.loc[np.isclose(tmp[set_col], baseline_set_value), variable]
            baseline = float(baseline_rows.mean()) if not baseline_rows.empty else np.nan
            last = float(values[-1])
            second_last = float(values[-2]) if len(values) >= 2 else np.nan

            abs_change = last - baseline if np.isfinite(baseline) else np.nan
            pct_change = (
                abs_change / baseline * 100
                if np.isfinite(abs_change) and baseline != 0
                else np.nan
            )
            abs_change_last2 = (
                last - second_last if np.isfinite(second_last) else np.nan
            )
            pct_change_last2 = (
                abs_change_last2 / second_last * 100
                if np.isfinite(abs_change_last2) and second_last != 0
                else np.nan
            )

            out = _base_metadata(metadata, id_cols)
            out.update(
                {
                    "Variable": variable,
                    "n_sets": int(len(tmp)),
                    "First_Set": float(sets[0]),
                    "Last_Set": float(sets[-1]),
                    "Second_Last_Set": float(sets[-2]) if len(sets) >= 2 else np.nan,
                    "Baseline_Set": float(baseline_set_value),
                    "Baseline_Available": bool(not baseline_rows.empty),
                    "Baseline": baseline,
                    "Last": last,
                    "SecondLast": second_last,
                    "Abs_Change": abs_change,
                    "Pct_Change": pct_change,
                    "Abs_Change_Last2": abs_change_last2,
                    "Pct_Change_Last2": pct_change_last2,
                }
            )
            rows.append(out)

    return pd.DataFrame(rows)


def emg_mvc_metrics_to_long(
    metrics_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    *,
    set_col: str,
    source_table: str,
    source_label: str,
    variables: Sequence[str],
    metrics: Optional[Sequence[str]] = None,
    include_raw_sets: bool = True,
    include_baseline_raw_set: bool = False,
    baseline_set_value: float = 0,
) -> pd.DataFrame:
    """Convert raw set values and derived summaries to reliability-long format."""
    rows: list[dict] = []
    metrics = list(metrics or DERIVED_METRICS)

    if include_raw_sets:
        id_cols = _available_id_cols(raw_df)
        for _, row in raw_df.iterrows():
            set_value = pd.to_numeric(row.get(set_col), errors="coerce")
            if pd.isna(set_value):
                continue
            if (
                not include_baseline_raw_set
                and np.isclose(float(set_value), float(baseline_set_value))
            ):
                continue
            for variable in variables:
                value = pd.to_numeric(row.get(variable), errors="coerce")
                if pd.isna(value):
                    continue
                metric = f"Set_{_set_label(float(set_value))}"
                metric_label = f"Set {_set_label(float(set_value))}"
                variable_label = _display_variable(variable)
                feature_label = f"{variable_label} {metric_label}"
                out = _base_metadata(row, id_cols)
                out.update(
                    {
                        "source_table": source_table,
                        "source_label": source_label,
                        "source_column": variable,
                        "variable": variable_label,
                        "metric": metric,
                        "metric_label": metric_label,
                        "feature": feature_label,
                        "feature_key": _make_feature_key(source_table, feature_label),
                        "value": float(value),
                    }
                )
                rows.append(out)

    id_cols = _available_id_cols(metrics_df)
    for _, row in metrics_df.iterrows():
        variable = row.get("Variable")
        if pd.isna(variable):
            continue
        variable_label = _display_variable(variable)
        for metric in metrics:
            value = pd.to_numeric(row.get(metric), errors="coerce")
            if pd.isna(value):
                continue
            metric_label = METRIC_LABELS.get(metric, metric.replace("_", " "))
            feature_label = f"{variable_label} {metric_label}"
            out = _base_metadata(row, id_cols)
            out.update(
                {
                    "source_table": source_table,
                    "source_label": source_label,
                    "source_column": variable,
                    "variable": variable_label,
                    "metric": metric,
                    "metric_label": metric_label,
                    "feature": feature_label,
                    "feature_key": _make_feature_key(source_table, feature_label),
                    "value": float(value),
                }
            )
            rows.append(out)

    long_df = pd.DataFrame(rows)
    if long_df.empty:
        return long_df
    return long_df.dropna(subset=["value"]).reset_index(drop=True)


def build_emg_mvc_features(
    dfs: Mapping[str, pd.DataFrame],
    component: str,
    *,
    variables: Optional[Sequence[str]] = None,
    channels: Optional[Sequence[str]] = None,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
    metrics: Optional[Sequence[str]] = None,
    include_raw_sets: bool = True,
    include_baseline_raw_set: bool = False,
    baseline_set_value: float = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one MVDC or MVIC EMG RMS reliability component."""
    if component not in COMPONENT_CONFIG:
        raise KeyError(
            f"Unknown MVC EMG component: {component}. "
            f"Use one of: {sorted(COMPONENT_CONFIG)}"
        )
    config = COMPONENT_CONFIG[component]
    key = config["df_key"]
    if key not in dfs:
        raise KeyError(f"Missing dataframe: {key}")

    raw_df = dfs[key].copy()
    selected_variables = list(variables or available_rms_variables(
        raw_df,
        set_col=config["set_col"],
        channels=channels,
        include_keywords=include_keywords,
        exclude_keywords=exclude_keywords,
    ))
    metrics_df = compute_emg_mvc_metrics(
        raw_df,
        set_col=config["set_col"],
        variables=selected_variables,
        baseline_set_value=baseline_set_value,
    )
    long_df = emg_mvc_metrics_to_long(
        metrics_df,
        raw_df,
        set_col=config["set_col"],
        source_table=config["source_table"],
        source_label=config["source_label"],
        variables=selected_variables,
        metrics=metrics,
        include_raw_sets=include_raw_sets,
        include_baseline_raw_set=include_baseline_raw_set,
        baseline_set_value=baseline_set_value,
    )
    return metrics_df, long_df


def emg_mvc_feature_inventory(long_df: pd.DataFrame) -> pd.DataFrame:
    """Summarise reliability coverage by component, variable, metric, and visit."""
    if long_df.empty:
        return long_df.copy()
    return (
        long_df.groupby(
            ["source_table", "variable", "metric", "feature_key", "feature", "visit"],
            dropna=False,
        )
        .agg(
            n_rows=("value", "size"),
            n_participants=("name_code", "nunique"),
            mean=("value", "mean"),
            sd=("value", "std"),
        )
        .reset_index()
    )


def save_emg_mvc_outputs(
    metrics_df: pd.DataFrame,
    long_df: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str,
) -> None:
    """Save derived summaries, reliability-long data, and feature inventory."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"{prefix}_derived_metrics.csv"
    long_path = output_dir / f"{prefix}_features_long.csv"
    inventory_path = output_dir / f"{prefix}_feature_inventory.csv"

    metrics_df.to_csv(metrics_path, index=False)
    long_df.to_csv(long_path, index=False)
    emg_mvc_feature_inventory(long_df).to_csv(inventory_path, index=False)

    print(f"Saved MVC EMG derived metrics: {metrics_path}")
    print(f"Saved MVC EMG long features: {long_path}")
    print(f"Saved MVC EMG feature inventory: {inventory_path}")
