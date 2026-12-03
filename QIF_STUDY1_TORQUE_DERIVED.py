"""Torque-derived outcomes for Study 1 QIF reliability analyses."""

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


TOTAL_TORQUE_SUMMARY_FEATURES = {
    "Extension Repetitions": "Total extension repetitions",
    "Total Extension Time (s)": "Total extension time (s)",
    "Average Extension Time (s)": "Average extension time (s)",
    "Total Extension Torque (Nm)": "Total extension torque (Nm)",
    "Total Extension Torque-Time (Nm.s)": "Total torque-time (Nm.s)",
    "Total Extension Torque-Time Integral (Nm.s)": "Total torque-time integral (Nm.s)",
    "Normalized Total Torque (Nm/kg)": "Body-mass-normalized total torque (Nm/kg)",
    "Normalized Total Torque-Time (Nm.s/kg)": "Body-mass-normalized total torque-time (Nm.s/kg)",
    "Normalized Total Torque-Time Integral (Nm.s/kg)": "Body-mass-normalized total torque-time integral (Nm.s/kg)",
}


TOTAL_TORQUE_SET_FEATURES = {
    "Extension Repetitions": "Set {set_id} extension repetitions",
    "Average Extension Time (s)": "Set {set_id} average extension time (s)",
    "Average Peak Torque (Nm)": "Set {set_id} average peak torque (Nm)",
    "Average Extension Torque (Nm)": "Set {set_id} average extension torque (Nm)",
    "Average SD of Torque (Nm)": "Set {set_id} torque SD (Nm)",
    "Average CV of Torque (%)": "Set {set_id} torque CV (%)",
}


TARGET_TORQUE_SET_FEATURES = {
    "Torque Difference (Nm)": "Set {set_id} target error (Nm)",
    "Torque Difference (%)": "Set {set_id} target error (%)",
    "SD of Peak Torques (Nm)": "Set {set_id} peak torque SD (Nm)",
    "CV of Peak Torques (%)": "Set {set_id} peak torque CV (%)",
}


MVDC_NORMALISED_TOTAL_TORQUE_FEATURES = {
    "Total Extension Torque (Nm)": "MVDC-normalized total extension torque",
    "Total Extension Torque-Time (Nm.s)": "MVDC-normalized total torque-time (s)",
    "Total Extension Torque-Time Integral (Nm.s)": "MVDC-normalized total torque-time integral (s)",
}


MVDC_NORMALISED_SET_TORQUE_FEATURES = {
    "Total Extension Torque (Nm)": "Set {set_id} MVDC-normalized extension torque",
    "Total Extension Torque-Time Integral (Nm.s)": "Set {set_id} MVDC-normalized torque-time integral (s)",
}


MVDC_SET_MATCHED_TOTAL_TORQUE_FEATURES = {
    "mvdc_normalized_extension_torque": "Set-matched MVDC-normalized total extension torque",
    "mvdc_normalized_torque_time_integral": "Set-matched MVDC-normalized total torque-time integral (s)",
}


MVDC_RESIDUAL_TORQUE_CAPACITY_TOTAL_TORQUE_FEATURES = {
    "residual_torque_capacity_normalized_extension_torque": (
        "Residual-MVDC-torque-capacity-normalized total extension torque (Nm)"
    ),
    "residual_torque_capacity_normalized_torque_time_integral": (
        "Residual-MVDC-torque-capacity-normalized total torque-time integral (Nm.s)"
    ),
}


def _available_id_cols(df: pd.DataFrame) -> List[str]:
    return [col for col in ID_COLS if col in df.columns]


def _base_metadata(row: pd.Series, id_cols: Sequence[str]) -> dict:
    return {col: row[col] for col in id_cols if col in row.index}


def _set_label(value) -> str:
    if pd.isna(value):
        return "NA"
    text = str(value).strip()
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text


def _as_numeric(value) -> float:
    return pd.to_numeric(value, errors="coerce")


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
    feature_label: str,
    value,
    set_id: Optional[str] = None,
) -> None:
    numeric_value = _as_numeric(value)
    if pd.isna(numeric_value):
        return
    out = _base_metadata(row, id_cols)
    out.update(
        {
            "source_table": source_table,
            "feature": feature_label,
            "feature_key": _make_feature_key(source_table, feature_label),
            "value": float(numeric_value),
        }
    )
    if set_id is not None:
        out["set_id"] = set_id
    rows.append(out)


def derive_total_torque_summary(
    merged_total_torque_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Create participant-level total QIF performance features from Total rows."""
    id_cols = _available_id_cols(merged_total_torque_summary)
    rows: list = []

    df = merged_total_torque_summary.copy()
    if "Set" in df.columns:
        df = df[df["Set"].astype(str).str.lower().eq("total")].copy()

    for _, row in df.iterrows():
        for column, label in TOTAL_TORQUE_SUMMARY_FEATURES.items():
            if column in row.index:
                _append_feature_row(
                    rows,
                    row=row,
                    id_cols=id_cols,
                    source_table="QIF_total_torque_summary",
                    feature_label=label,
                    value=row[column],
                    set_id="Total",
                )
    return pd.DataFrame(rows)


def _derive_mvdc_baseline_peak_torque(
    merged_mvdc: pd.DataFrame,
    *,
    set_col: str = "MVDC Set",
    torque_col: str = "Peak Torque (Nm)",
) -> pd.DataFrame:
    """Extract visit-specific baseline MVDC peak torque for each participant."""
    required = {"visit", "name_code", set_col, torque_col}
    missing = required.difference(merged_mvdc.columns)
    if missing:
        raise KeyError(f"MVDC baseline normalisation requires columns: {sorted(missing)}")

    df = merged_mvdc.copy()
    df["_mvdc_set_num"] = pd.to_numeric(df[set_col], errors="coerce")
    df["_mvdc_peak_torque"] = pd.to_numeric(df[torque_col], errors="coerce")
    df = df.dropna(subset=["visit", "name_code", "_mvdc_set_num", "_mvdc_peak_torque"])
    if df.empty:
        return pd.DataFrame(columns=["visit", "name_code", "MVDC Baseline Peak Torque (Nm)"])

    idx = df.groupby(["visit", "name_code"], dropna=False)["_mvdc_set_num"].idxmin()
    baseline = df.loc[idx, ["visit", "name_code", "_mvdc_peak_torque"]].copy()
    baseline = baseline.rename(columns={"_mvdc_peak_torque": "MVDC Baseline Peak Torque (Nm)"})
    return baseline.reset_index(drop=True)


def derive_mvdc_normalised_total_torque_summary(
    merged_total_torque_summary: pd.DataFrame,
    merged_mvdc: pd.DataFrame,
) -> pd.DataFrame:
    """Create total QIF performance features normalised to same-visit MVDC baseline torque."""
    id_cols = _available_id_cols(merged_total_torque_summary)
    rows: list = []

    df = merged_total_torque_summary.copy()
    if "Set" in df.columns:
        df = df[df["Set"].astype(str).str.lower().eq("total")].copy()

    baseline = _derive_mvdc_baseline_peak_torque(merged_mvdc)
    if baseline.empty:
        return pd.DataFrame()

    df = df.merge(baseline, on=["visit", "name_code"], how="left")

    for _, row in df.iterrows():
        mvdc_baseline = _as_numeric(row.get("MVDC Baseline Peak Torque (Nm)"))
        if not np.isfinite(mvdc_baseline) or mvdc_baseline == 0:
            continue
        for column, label in MVDC_NORMALISED_TOTAL_TORQUE_FEATURES.items():
            if column in row.index:
                value = _as_numeric(row[column]) / mvdc_baseline
                _append_feature_row(
                    rows,
                    row=row,
                    id_cols=id_cols,
                    source_table="QIF_total_torque_MVDC_normalised_summary",
                    feature_label=label,
                    value=value,
                    set_id="Total",
                )
    return pd.DataFrame(rows)


def derive_mvdc_normalised_total_torque_sets(
    merged_total_torque: pd.DataFrame,
    merged_mvdc: pd.DataFrame,
    *,
    max_set: Optional[int] = None,
) -> pd.DataFrame:
    """Create set-level QIF torque features normalised to same-set MVDC peak torque.

    Matching is performed by visit, participant, and set number:

        QIF Set 1 / MVDC Set 1
        QIF Set 2 / MVDC Set 2

    MVDC Set 0 is excluded because it is the fresh baseline denominator used
    for total QIF normalisation.
    """
    matched = _build_set_matched_mvdc_normalised_torque(
        merged_total_torque,
        merged_mvdc,
        max_set=max_set,
    )
    if matched.empty:
        return pd.DataFrame()

    id_cols = _available_id_cols(merged_total_torque)
    rows: list = []

    for _, row in matched.iterrows():
        set_id = _set_label(row.get("Set"))
        for column, template in MVDC_NORMALISED_SET_TORQUE_FEATURES.items():
            normalised_col = f"_mvdc_normalised_{column}"
            if normalised_col in row.index:
                _append_feature_row(
                    rows,
                    row=row,
                    id_cols=id_cols,
                    source_table="QIF_set_torque_MVDC_normalised",
                    feature_label=template.format(set_id=set_id),
                    value=row[normalised_col],
                    set_id=set_id,
                )

    return pd.DataFrame(rows)


def _build_set_matched_mvdc_normalised_torque(
    merged_total_torque: pd.DataFrame,
    merged_mvdc: pd.DataFrame,
    *,
    max_set: Optional[int] = None,
) -> pd.DataFrame:
    """Match QIF set torque rows to same-visit, same-set MVDC peak torque."""
    required_total = {"visit", "name_code", "Set"}
    required_mvdc = {"visit", "name_code", "MVDC Set", "Peak Torque (Nm)"}
    missing_total = required_total.difference(merged_total_torque.columns)
    missing_mvdc = required_mvdc.difference(merged_mvdc.columns)
    if missing_total:
        raise KeyError(f"Set-level MVDC normalisation requires total torque columns: {sorted(missing_total)}")
    if missing_mvdc:
        raise KeyError(f"Set-level MVDC normalisation requires MVDC columns: {sorted(missing_mvdc)}")

    total = merged_total_torque.copy()
    total = total[~total["Set"].astype(str).str.lower().eq("total")].copy()
    total["_set_num"] = pd.to_numeric(total["Set"], errors="coerce")
    total = total.dropna(subset=["visit", "name_code", "_set_num"])
    if max_set is not None:
        total = total[total["_set_num"] <= max_set].copy()

    mvdc = merged_mvdc.copy()
    mvdc["_set_num"] = pd.to_numeric(mvdc["MVDC Set"], errors="coerce")
    mvdc["_mvdc_peak_torque"] = pd.to_numeric(mvdc["Peak Torque (Nm)"], errors="coerce")
    mvdc = mvdc.dropna(subset=["visit", "name_code", "_set_num", "_mvdc_peak_torque"])
    mvdc = mvdc[mvdc["_set_num"] > 0].copy()
    mvdc = mvdc[["visit", "name_code", "_set_num", "_mvdc_peak_torque"]].drop_duplicates(
        subset=["visit", "name_code", "_set_num"],
        keep="first",
    )

    df = total.merge(
        mvdc,
        on=["visit", "name_code", "_set_num"],
        how="left",
    )

    df["_mvdc_peak_torque"] = pd.to_numeric(df["_mvdc_peak_torque"], errors="coerce")
    df = df[df["_mvdc_peak_torque"].notna() & (df["_mvdc_peak_torque"] != 0)].copy()
    for column in MVDC_NORMALISED_SET_TORQUE_FEATURES:
        if column in df.columns:
            df[f"_mvdc_normalised_{column}"] = (
                pd.to_numeric(df[column], errors="coerce") / df["_mvdc_peak_torque"]
            )
    return df


def derive_mvdc_set_matched_total_torque_summary(
    merged_total_torque: pd.DataFrame,
    merged_mvdc: pd.DataFrame,
    *,
    max_set: Optional[int] = None,
) -> pd.DataFrame:
    """Sum set-matched QIF/MVDC ratios into participant-level total metrics."""
    matched = _build_set_matched_mvdc_normalised_torque(
        merged_total_torque,
        merged_mvdc,
        max_set=max_set,
    )
    if matched.empty:
        return pd.DataFrame()

    id_cols = _available_id_cols(merged_total_torque)
    rows: list = []
    torque_col = "_mvdc_normalised_Total Extension Torque (Nm)"
    tti_col = "_mvdc_normalised_Total Extension Torque-Time Integral (Nm.s)"

    group_cols = [col for col in id_cols if col in matched.columns]
    for _, group in matched.groupby(group_cols, dropna=False):
        base_row = group.iloc[-1]
        totals = {
            "mvdc_normalized_extension_torque": (
                pd.to_numeric(group[torque_col], errors="coerce").sum(min_count=1)
                if torque_col in group.columns
                else np.nan
            ),
            "mvdc_normalized_torque_time_integral": (
                pd.to_numeric(group[tti_col], errors="coerce").sum(min_count=1)
                if tti_col in group.columns
                else np.nan
            ),
        }
        for key, label in MVDC_SET_MATCHED_TOTAL_TORQUE_FEATURES.items():
            _append_feature_row(
                rows,
                row=base_row,
                id_cols=id_cols,
                source_table="QIF_set_matched_MVDC_normalised_total_summary",
                feature_label=label,
                value=totals[key],
                set_id="Summary",
            )

    return pd.DataFrame(rows)


def derive_mvdc_residual_torque_capacity_normalised_total_torque_summary(
    merged_total_torque: pd.DataFrame,
    merged_mvdc: pd.DataFrame,
    *,
    max_set: Optional[int] = None,
) -> pd.DataFrame:
    """Sum QIF set torque after normalising by residual MVDC torque capacity.

    For each set:

        residual MVDC torque capacity = same-set MVDC peak torque / baseline MVDC peak torque
        normalised QIF exposure = QIF set exposure / residual MVDC torque capacity

    The set-level normalised values are summed into participant-level totals.
    Because the residual-capacity denominator is dimensionless, these features
    retain the original torque or torque-time units.
    """
    matched = _build_set_matched_mvdc_normalised_torque(
        merged_total_torque,
        merged_mvdc,
        max_set=max_set,
    )
    if matched.empty:
        return pd.DataFrame()

    baseline = _derive_mvdc_baseline_peak_torque(merged_mvdc)
    if baseline.empty:
        return pd.DataFrame()

    matched = matched.merge(baseline, on=["visit", "name_code"], how="left")
    matched["_mvdc_baseline_peak_torque"] = pd.to_numeric(
        matched["MVDC Baseline Peak Torque (Nm)"],
        errors="coerce",
    )
    matched["_mvdc_residual_torque_capacity_ratio"] = (
        pd.to_numeric(matched["_mvdc_peak_torque"], errors="coerce")
        / matched["_mvdc_baseline_peak_torque"]
    )
    matched = matched[
        matched["_mvdc_residual_torque_capacity_ratio"].notna()
        & (matched["_mvdc_residual_torque_capacity_ratio"] != 0)
    ].copy()
    if matched.empty:
        return pd.DataFrame()

    if "Total Extension Torque (Nm)" in matched.columns:
        matched["_residual_torque_capacity_normalised_Total Extension Torque (Nm)"] = (
            pd.to_numeric(matched["Total Extension Torque (Nm)"], errors="coerce")
            / matched["_mvdc_residual_torque_capacity_ratio"]
        )
    if "Total Extension Torque-Time Integral (Nm.s)" in matched.columns:
        matched["_residual_torque_capacity_normalised_Total Extension Torque-Time Integral (Nm.s)"] = (
            pd.to_numeric(matched["Total Extension Torque-Time Integral (Nm.s)"], errors="coerce")
            / matched["_mvdc_residual_torque_capacity_ratio"]
        )

    id_cols = _available_id_cols(merged_total_torque)
    rows: list = []
    torque_col = "_residual_torque_capacity_normalised_Total Extension Torque (Nm)"
    tti_col = "_residual_torque_capacity_normalised_Total Extension Torque-Time Integral (Nm.s)"

    group_cols = [col for col in id_cols if col in matched.columns]
    for _, group in matched.groupby(group_cols, dropna=False):
        base_row = group.iloc[-1]
        totals = {
            "residual_torque_capacity_normalized_extension_torque": (
                pd.to_numeric(group[torque_col], errors="coerce").sum(min_count=1)
                if torque_col in group.columns
                else np.nan
            ),
            "residual_torque_capacity_normalized_torque_time_integral": (
                pd.to_numeric(group[tti_col], errors="coerce").sum(min_count=1)
                if tti_col in group.columns
                else np.nan
            ),
        }
        for key, label in MVDC_RESIDUAL_TORQUE_CAPACITY_TOTAL_TORQUE_FEATURES.items():
            _append_feature_row(
                rows,
                row=base_row,
                id_cols=id_cols,
                source_table="QIF_residual_MVDC_torque_capacity_normalised_total_summary",
                feature_label=label,
                value=totals[key],
                set_id="Summary",
            )

    return pd.DataFrame(rows)


def derive_mvdc_remaining_capacity_normalised_total_torque_summary(
    merged_total_torque: pd.DataFrame,
    merged_mvdc: pd.DataFrame,
    *,
    max_set: Optional[int] = None,
) -> pd.DataFrame:
    """Backward-compatible alias for the residual torque capacity summary."""
    return derive_mvdc_residual_torque_capacity_normalised_total_torque_summary(
        merged_total_torque,
        merged_mvdc,
        max_set=max_set,
    )


def derive_total_torque_sets(
    merged_total_torque: pd.DataFrame,
) -> pd.DataFrame:
    """Create set-specific total-torque features excluding the Total summary row."""
    id_cols = _available_id_cols(merged_total_torque)
    rows: list = []
    df = merged_total_torque.copy()
    df = df[~df["Set"].astype(str).str.lower().eq("total")].copy()

    for _, row in df.iterrows():
        set_id = _set_label(row.get("Set"))
        for column, template in TOTAL_TORQUE_SET_FEATURES.items():
            if column in row.index:
                label = template.format(set_id=set_id)
                _append_feature_row(
                    rows,
                    row=row,
                    id_cols=id_cols,
                    source_table="QIF_total_torque_sets",
                    feature_label=label,
                    value=row[column],
                    set_id=set_id,
                )
    return pd.DataFrame(rows)


def derive_qif_completion_summary(
    merged_total_torque: pd.DataFrame,
) -> pd.DataFrame:
    """Create participant-level fatigue tolerance features from set rows."""
    id_cols = _available_id_cols(merged_total_torque)
    rows: list = []
    df = merged_total_torque.copy()
    df = df[~df["Set"].astype(str).str.lower().eq("total")].copy()

    for _, group in df.groupby(id_cols, dropna=False):
        if group.empty:
            continue
        group = group.copy()
        group["_set_num"] = pd.to_numeric(group["Set"], errors="coerce")
        group = group.sort_values("_set_num")
        base_row = group.iloc[-1]

        valid_sets = group["_set_num"].dropna()
        n_sets_reached = int(valid_sets.max()) if not valid_sets.empty else len(group)
        final_set_reps = group["Extension Repetitions"].iloc[-1] if "Extension Repetitions" in group.columns else np.nan

        _append_feature_row(
            rows,
            row=base_row,
            id_cols=id_cols,
            source_table="QIF_completion_summary",
            feature_label="Number of QIF sets reached",
            value=n_sets_reached,
            set_id="Summary",
        )
        _append_feature_row(
            rows,
            row=base_row,
            id_cols=id_cols,
            source_table="QIF_completion_summary",
            feature_label="Final set extension repetitions",
            value=final_set_reps,
            set_id="Summary",
        )

    return pd.DataFrame(rows)


def derive_target_torque_sets(
    merged_target_torque: pd.DataFrame,
    *,
    max_set: Optional[int] = 5,
) -> pd.DataFrame:
    """Create set-specific target torque accuracy and variability features."""
    id_cols = _available_id_cols(merged_target_torque)
    rows: list = []

    for _, row in merged_target_torque.iterrows():
        set_id = _set_label(row.get("Set"))
        try:
            set_num = int(set_id)
        except ValueError:
            set_num = None
        if max_set is not None and set_num is not None and set_num > max_set:
            continue
        for column, template in TARGET_TORQUE_SET_FEATURES.items():
            if column in row.index:
                label = template.format(set_id=set_id)
                _append_feature_row(
                    rows,
                    row=row,
                    id_cols=id_cols,
                    source_table="QIF_target_torque_sets",
                    feature_label=label,
                    value=row[column],
                    set_id=set_id,
                )
    return pd.DataFrame(rows)


def build_torque_features(
    dfs: Mapping[str, pd.DataFrame],
    *,
    include_total_summary: bool = True,
    include_mvdc_normalised_summary: bool = False,
    include_mvdc_set_matched_total_summary: bool = False,
    include_mvdc_residual_torque_capacity_total_summary: bool = False,
    include_mvdc_remaining_capacity_total_summary: bool = False,
    include_mvdc_normalised_sets: bool = False,
    include_completion_summary: bool = True,
    include_total_sets: bool = False,
    include_target_sets: bool = True,
    max_target_set: Optional[int] = 5,
    max_mvdc_normalised_set: Optional[int] = None,
) -> pd.DataFrame:
    """Build tidy long torque features from imported Study 1 torque dataframes."""
    frames: List[pd.DataFrame] = []

    if include_total_summary:
        key = "MERGED_QIF_total_torque_results_norm_SUMMARY"
        if key not in dfs:
            raise KeyError(f"Missing dataframe: {key}")
        frames.append(derive_total_torque_summary(dfs[key]))

    if include_mvdc_normalised_summary:
        total_key = "MERGED_QIF_total_torque_results_norm_SUMMARY"
        mvdc_key = "MERGED_QIF_MVDC_results"
        missing = [key for key in [total_key, mvdc_key] if key not in dfs]
        if missing:
            raise KeyError(f"Missing dataframe(s): {missing}")
        frames.append(
            derive_mvdc_normalised_total_torque_summary(
                dfs[total_key],
                dfs[mvdc_key],
            )
        )

    if include_mvdc_normalised_sets:
        total_key = "MERGED_QIF_total_torque_results_norm"
        mvdc_key = "MERGED_QIF_MVDC_results"
        missing = [key for key in [total_key, mvdc_key] if key not in dfs]
        if missing:
            raise KeyError(f"Missing dataframe(s): {missing}")
        frames.append(
            derive_mvdc_normalised_total_torque_sets(
                dfs[total_key],
                dfs[mvdc_key],
                max_set=max_mvdc_normalised_set,
            )
        )

    if include_mvdc_set_matched_total_summary:
        total_key = "MERGED_QIF_total_torque_results_norm"
        mvdc_key = "MERGED_QIF_MVDC_results"
        missing = [key for key in [total_key, mvdc_key] if key not in dfs]
        if missing:
            raise KeyError(f"Missing dataframe(s): {missing}")
        frames.append(
            derive_mvdc_set_matched_total_torque_summary(
                dfs[total_key],
                dfs[mvdc_key],
                max_set=max_mvdc_normalised_set,
            )
        )

    if (
        include_mvdc_residual_torque_capacity_total_summary
        or include_mvdc_remaining_capacity_total_summary
    ):
        total_key = "MERGED_QIF_total_torque_results_norm"
        mvdc_key = "MERGED_QIF_MVDC_results"
        missing = [key for key in [total_key, mvdc_key] if key not in dfs]
        if missing:
            raise KeyError(f"Missing dataframe(s): {missing}")
        frames.append(
            derive_mvdc_residual_torque_capacity_normalised_total_torque_summary(
                dfs[total_key],
                dfs[mvdc_key],
                max_set=max_mvdc_normalised_set,
            )
        )

    if include_total_sets:
        key = "MERGED_QIF_total_torque_results_norm"
        if key not in dfs:
            raise KeyError(f"Missing dataframe: {key}")
        frames.append(derive_total_torque_sets(dfs[key]))

    if include_completion_summary:
        key = "MERGED_QIF_total_torque_results_norm"
        if key not in dfs:
            raise KeyError(f"Missing dataframe: {key}")
        frames.append(derive_qif_completion_summary(dfs[key]))

    if include_target_sets:
        key = "MERGED_QIF_target_torque_results"
        if key not in dfs:
            raise KeyError(f"Missing dataframe: {key}")
        frames.append(derive_target_torque_sets(dfs[key], max_set=max_target_set))

    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["value"]).reset_index(drop=True)
    return out


def torque_feature_inventory(torque_long: pd.DataFrame) -> pd.DataFrame:
    """Summarise torque-feature coverage by source table and visit."""
    if torque_long.empty:
        return torque_long.copy()
    group_cols = ["source_table", "feature_key", "feature", "visit"]
    if "set_id" in torque_long.columns:
        group_cols.insert(3, "set_id")
    return (
        torque_long.groupby(group_cols, dropna=False)
        .agg(
            n_rows=("value", "size"),
            n_participants=("name_code", "nunique"),
            mean=("value", "mean"),
            sd=("value", "std"),
        )
        .reset_index()
    )


def save_torque_outputs(
    torque_long: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str = "torque",
) -> None:
    """Save torque long table and inventory."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torque_long.to_csv(out_dir / f"{prefix}_features_long.csv", index=False)
    torque_feature_inventory(torque_long).to_csv(
        out_dir / f"{prefix}_feature_inventory.csv",
        index=False,
    )
