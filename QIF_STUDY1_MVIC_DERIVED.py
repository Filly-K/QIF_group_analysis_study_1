"""MVIC-derived outcomes for Study 1 QIF reliability analyses."""

from __future__ import annotations

from pathlib import Path
from typing import List, Mapping, Optional, Sequence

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

MVIC_DEFAULT_VARIABLES = [
    "Delta Peak Torque (Nm)",
    "10%-90% Torque rate (Nm/s)",
    "20%-80% Torque rate (Nm/s)",
    "Superimposed Twitch (Nm)",
]

MVIC_METRICS = [
    "Baseline",
    "Final",
    "SecondLast",
    "CommonLast",
    "CommonSecondLast",
    "Abs_Change",
    "Pct_Change",
    "Abs_Change_Last2",
    "Pct_Change_Last2",
    "Abs_Change_CommonLast",
    "Pct_Change_CommonLast",
    "Abs_Change_CommonLast2",
    "Pct_Change_CommonLast2",
    "Slope",
]

MVIC_METRIC_LABELS = {
    "Baseline": "Baseline",
    "Final": "Last",
    "SecondLast": "Second Last",
    "CommonLast": "Last Common",
    "CommonSecondLast": "Second Last Common",
    "Abs_Change": "Absolute Change",
    "Pct_Change": "Percent Change",
    "Abs_Change_Last2": "Absolute Change Last 2",
    "Pct_Change_Last2": "Percent Change Last 2",
    "Abs_Change_CommonLast": "Absolute Change to Last Common",
    "Pct_Change_CommonLast": "Percent Change to Last Common",
    "Abs_Change_CommonLast2": "Absolute Change Second Last Common to Last Common",
    "Pct_Change_CommonLast2": "Percent Change Second Last Common to Last Common",
    "Slope": "Linear Trend",
}


def _available_id_cols(df: pd.DataFrame) -> List[str]:
    return [col for col in ID_COLS if col in df.columns]


def _base_metadata(row: pd.Series, id_cols: Sequence[str]) -> dict:
    return {col: row[col] for col in id_cols if col in row.index}


def _as_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _make_feature_key(source_table: str, feature_label: str) -> str:
    clean = (
        str(feature_label)
        .replace(" ", "_")
        .replace("/", "_per_")
        .replace("%", "pct")
        .replace("(", "")
        .replace(")", "")
    )
    while "__" in clean:
        clean = clean.replace("__", "_")
    return f"{source_table}__{clean}"


def _append_feature_row(
    rows: list,
    *,
    row: pd.Series,
    id_cols: Sequence[str],
    source_table: str,
    variable: str,
    metric: str,
    value,
) -> None:
    numeric_value = pd.to_numeric(value, errors="coerce")
    if pd.isna(numeric_value):
        return
    metric_label = MVIC_METRIC_LABELS.get(metric, str(metric).replace("_", " "))
    feature_label = f"{variable} {metric_label}"
    out = _base_metadata(row, id_cols)
    out.update(
        {
            "source_table": source_table,
            "variable": variable,
            "metric": metric,
            "metric_label": metric_label,
            "feature": feature_label,
            "feature_key": _make_feature_key(source_table, feature_label),
            "value": float(numeric_value),
        }
    )
    rows.append(out)


def _build_common_set_lookup(
    df: pd.DataFrame,
    *,
    set_col: str,
    variables: Sequence[str],
) -> dict:
    """Find V1/V2-matched terminal sets per participant and variable."""
    if "visit" not in df.columns or "name_code" not in df.columns:
        return {}

    lookup: dict = {}
    for name_code, participant_df in df.groupby("name_code", dropna=False):
        for variable in variables:
            if variable not in participant_df.columns:
                continue

            visit_sets: dict[str, set[float]] = {}
            visit_last: dict[str, float] = {}
            for visit, visit_df in participant_df.groupby("visit", dropna=False):
                tmp = visit_df[[set_col, variable]].copy()
                tmp[set_col] = _as_numeric(tmp[set_col])
                tmp[variable] = _as_numeric(tmp[variable])
                tmp = tmp.dropna(subset=[set_col, variable])
                if tmp.empty:
                    continue
                sets = set(tmp[set_col].astype(float))
                visit_sets[str(visit)] = sets
                visit_last[str(visit)] = max(sets)

            if len(visit_last) < 2:
                continue

            common_last = min(visit_last.values())
            common_second_last = common_last - 1
            if not all(common_second_last in sets for sets in visit_sets.values()):
                common_second_last = np.nan

            lookup[(name_code, variable)] = {
                "Common_Last_Set": float(common_last),
                "Common_Second_Last_Set": (
                    float(common_second_last)
                    if np.isfinite(common_second_last)
                    else np.nan
                ),
            }

    return lookup


def _value_at_set(tmp: pd.DataFrame, set_col: str, variable: str, target_set) -> float:
    target_set = pd.to_numeric(target_set, errors="coerce")
    if pd.isna(target_set):
        return np.nan
    values = tmp.loc[np.isclose(tmp[set_col], float(target_set)), variable]
    if values.empty:
        return np.nan
    return float(values.iloc[0])


def compute_mvic_change_metrics(
    merged_mvic_results: pd.DataFrame,
    *,
    set_col: str = "MVIC Set",
    variables: Optional[Sequence[str]] = None,
    baseline_set_value: float = 0,
) -> pd.DataFrame:
    """Compute within-test MVIC fatigue/change metrics per participant and visit."""
    if set_col not in merged_mvic_results.columns:
        raise KeyError(f"Missing required column: {set_col}")

    variables = list(variables or MVIC_DEFAULT_VARIABLES)
    id_cols = _available_id_cols(merged_mvic_results)
    group_cols = [col for col in ["visit", "name_code"] if col in merged_mvic_results.columns]
    if not group_cols:
        raise KeyError("MVIC results must contain at least visit and name_code identifiers.")

    common_sets = _build_common_set_lookup(
        merged_mvic_results,
        set_col=set_col,
        variables=variables,
    )
    rows: list[dict] = []

    for _, group in merged_mvic_results.groupby(group_cols, dropna=False):
        meta_source = group.iloc[0]

        for variable in variables:
            if variable not in group.columns:
                continue

            tmp = group[[set_col, variable]].copy()
            tmp[set_col] = _as_numeric(tmp[set_col])
            tmp[variable] = _as_numeric(tmp[variable])
            tmp = tmp.dropna(subset=[set_col, variable]).sort_values(set_col)

            if len(tmp) < 2:
                continue

            sets = tmp[set_col].to_numpy(dtype=float)
            values = tmp[variable].to_numpy(dtype=float)
            unique_sets = np.array(sorted(tmp[set_col].unique()), dtype=float)

            baseline_rows = tmp.loc[np.isclose(tmp[set_col], baseline_set_value), variable]
            baseline = (
                float(baseline_rows.mean())
                if not baseline_rows.empty
                else float(values[0])
            )
            final = _value_at_set(tmp, set_col, variable, unique_sets[-1])
            second_last_set = unique_sets[-2] if len(unique_sets) >= 2 else np.nan
            second_last = _value_at_set(tmp, set_col, variable, second_last_set)

            name_code = meta_source.get("name_code")
            common_info = common_sets.get((name_code, variable), {})
            common_last_set = common_info.get("Common_Last_Set", np.nan)
            common_second_last_set = common_info.get("Common_Second_Last_Set", np.nan)
            common_last = _value_at_set(tmp, set_col, variable, common_last_set)
            common_second_last = _value_at_set(
                tmp,
                set_col,
                variable,
                common_second_last_set,
            )

            abs_change = final - baseline
            pct_change = (
                (abs_change / baseline) * 100
                if np.isfinite(baseline) and baseline != 0
                else np.nan
            )
            abs_change_last2 = (
                final - second_last
                if np.isfinite(final) and np.isfinite(second_last)
                else np.nan
            )
            pct_change_last2 = (
                (abs_change_last2 / second_last) * 100
                if np.isfinite(abs_change_last2)
                and np.isfinite(second_last)
                and second_last != 0
                else np.nan
            )
            abs_change_common_last = (
                common_last - baseline
                if np.isfinite(common_last) and np.isfinite(baseline)
                else np.nan
            )
            pct_change_common_last = (
                (abs_change_common_last / baseline) * 100
                if np.isfinite(abs_change_common_last)
                and np.isfinite(baseline)
                and baseline != 0
                else np.nan
            )
            abs_change_common_last2 = (
                common_last - common_second_last
                if np.isfinite(common_last) and np.isfinite(common_second_last)
                else np.nan
            )
            pct_change_common_last2 = (
                (abs_change_common_last2 / common_second_last) * 100
                if np.isfinite(abs_change_common_last2)
                and np.isfinite(common_second_last)
                and common_second_last != 0
                else np.nan
            )

            try:
                slope, intercept = np.polyfit(sets, values, 1)
                if len(values) >= 2 and np.nanstd(values) > 0 and np.nanstd(sets) > 0:
                    r_val = np.corrcoef(sets, values)[0, 1]
                    r2 = float(r_val**2)
                else:
                    r2 = np.nan
                slope = float(slope)
            except Exception:
                slope = np.nan
                r2 = np.nan

            out = _base_metadata(meta_source, id_cols)
            out.update(
                {
                    "Variable": variable,
                    "n_sets": int(len(tmp)),
                    "First_Set": float(sets[0]),
                    "Last_Set": float(unique_sets[-1]),
                    "Second_Last_Set": float(second_last_set),
                    "Common_Last_Set": common_last_set,
                    "Common_Second_Last_Set": common_second_last_set,
                    "Baseline": baseline,
                    "Final": final,
                    "SecondLast": second_last,
                    "CommonLast": common_last,
                    "CommonSecondLast": common_second_last,
                    "Abs_Change": abs_change,
                    "Pct_Change": pct_change,
                    "Abs_Change_Last2": abs_change_last2,
                    "Pct_Change_Last2": pct_change_last2,
                    "Abs_Change_CommonLast": abs_change_common_last,
                    "Pct_Change_CommonLast": pct_change_common_last,
                    "Abs_Change_CommonLast2": abs_change_common_last2,
                    "Pct_Change_CommonLast2": pct_change_common_last2,
                    "Slope": slope,
                    "R2": r2,
                }
            )
            rows.append(out)

    return pd.DataFrame(rows)


def mvic_change_metrics_to_long(
    mvic_change_metrics: pd.DataFrame,
    *,
    source_table: str = "QIF_MVIC_change_metrics",
    metrics: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Convert MVIC change metrics to the tidy long reliability input format."""
    if mvic_change_metrics.empty:
        return pd.DataFrame()

    metrics = list(metrics or MVIC_METRICS)
    id_cols = _available_id_cols(mvic_change_metrics)
    rows: list = []

    for _, row in mvic_change_metrics.iterrows():
        variable = row.get("Variable")
        if pd.isna(variable):
            continue
        for metric in metrics:
            if metric in row.index:
                _append_feature_row(
                    rows,
                    row=row,
                    id_cols=id_cols,
                    source_table=source_table,
                    variable=str(variable),
                    metric=metric,
                    value=row[metric],
                )

    return pd.DataFrame(rows)


def build_mvic_features(
    dfs: Mapping[str, pd.DataFrame],
    *,
    variables: Optional[Sequence[str]] = None,
    metrics: Optional[Sequence[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build MVIC change-metric wide table and tidy long reliability features."""
    key = "MERGED_QIF_MVIC_results_full"
    if key not in dfs:
        raise KeyError(f"Missing dataframe: {key}")

    change_metrics = compute_mvic_change_metrics(
        dfs[key],
        variables=variables,
    )
    long_features = mvic_change_metrics_to_long(
        change_metrics,
        metrics=metrics,
    )
    if not long_features.empty:
        long_features = long_features.dropna(subset=["value"]).reset_index(drop=True)
    return change_metrics, long_features


def mvic_feature_inventory(mvic_long: pd.DataFrame) -> pd.DataFrame:
    """Summarise MVIC-feature coverage by variable, metric, and visit."""
    if mvic_long.empty:
        return mvic_long.copy()
    return (
        mvic_long.groupby(
            ["source_table", "variable", "metric", "metric_label", "feature_key", "feature", "visit"],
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


def save_mvic_outputs(
    mvic_change_metrics: pd.DataFrame,
    mvic_long: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str = "mvic",
) -> None:
    """Save MVIC change metrics, long features, and feature inventory."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    change_path = out_dir / f"{prefix}_change_metrics.csv"
    long_path = out_dir / f"{prefix}_features_long.csv"
    inventory_path = out_dir / f"{prefix}_feature_inventory.csv"

    mvic_change_metrics.to_csv(change_path, index=False)
    mvic_long.to_csv(long_path, index=False)
    mvic_feature_inventory(mvic_long).to_csv(inventory_path, index=False)

    print(f"Saved MVIC change metrics: {change_path}")
    print(f"Saved MVIC long features: {long_path}")
    print(f"Saved MVIC feature inventory: {inventory_path}")
