"""Outlier sensitivity workflow for Study 1 QIF reliability analyses."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

import QIF_STUDY1_RELIABILITY as study1_reliability
import QIF_STUDY1_RELIABILITY_PLOTS as study1_rel_plots


def filter_reliability_features(
    reliability_df: pd.DataFrame,
    *,
    feature_keys: Optional[Sequence[str]] = None,
    source_table: Optional[str] = None,
    min_icc: Optional[float] = None,
    max_icc: Optional[float] = None,
    min_cv_pct: Optional[float] = None,
    max_cv_pct: Optional[float] = None,
    basic_fatigue_only: bool = False,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Return reliability rows matching the same filters used for plotting."""
    df = reliability_df.copy()
    if feature_keys is not None:
        df = df[df["feature_key"].astype(str).isin([str(key) for key in feature_keys])]
    if source_table is not None and "source_table" in df.columns:
        df = df[df["source_table"].astype(str).eq(str(source_table))]
    if basic_fatigue_only:
        if "metric" not in df.columns:
            raise KeyError("basic_fatigue_only=True requires a 'metric' column.")
        df = df[df["metric"].astype(str).isin(study1_rel_plots.BASIC_FATIGUE_METRICS)]
    if include_keywords or exclude_keywords:
        label_text = pd.Series("", index=df.index, dtype="object")
        for column in ["feature", "variable", "metric", "metric_label"]:
            if column in df.columns:
                label_text = label_text + " " + df[column].fillna("").astype(str)
        if include_keywords:
            pattern = "|".join(re.escape(str(term)) for term in include_keywords)
            df = df[label_text.str.contains(pattern, case=False, regex=True)]
            label_text = label_text.loc[df.index]
        if exclude_keywords:
            pattern = "|".join(re.escape(str(term)) for term in exclude_keywords)
            df = df[~label_text.str.contains(pattern, case=False, regex=True)]
    if min_icc is not None:
        df = df[df["icc_mixed_absolute_single"] >= min_icc]
    if max_icc is not None:
        df = df[df["icc_mixed_absolute_single"] <= max_icc]
    if min_cv_pct is not None:
        df = df[df["cv_pct"] >= min_cv_pct]
    if max_cv_pct is not None:
        df = df[df["cv_pct"] <= max_cv_pct]
    return df.reset_index(drop=True)


def remove_outliers_from_long(
    long_df: pd.DataFrame,
    outlier_audit: pd.DataFrame,
    *,
    feature_col: str = "feature_key",
    participant_col: str = "name_code",
) -> pd.DataFrame:
    """Remove flagged participant-feature pairs from a tidy long reliability table."""
    if outlier_audit.empty:
        return long_df.copy()
    required = {feature_col, participant_col, "is_outlier"}
    missing = required.difference(outlier_audit.columns)
    if missing:
        raise KeyError(f"outlier_audit is missing required columns: {sorted(missing)}")

    flagged_pairs = (
        outlier_audit.loc[outlier_audit["is_outlier"], [feature_col, participant_col]]
        .dropna()
        .drop_duplicates()
        .assign(_remove_outlier=True)
    )
    if flagged_pairs.empty:
        return long_df.copy()

    merged = long_df.merge(
        flagged_pairs,
        on=[feature_col, participant_col],
        how="left",
    )
    return (
        merged[merged["_remove_outlier"].isna()]
        .drop(columns=["_remove_outlier"])
        .reset_index(drop=True)
    )


def build_outlier_sensitivity(
    long_df: pd.DataFrame,
    wide_df: pd.DataFrame,
    reliability_df: pd.DataFrame,
    *,
    feature_keys: Optional[Sequence[str]] = None,
    source_table: Optional[str] = None,
    min_icc: Optional[float] = None,
    max_icc: Optional[float] = None,
    min_cv_pct: Optional[float] = None,
    max_cv_pct: Optional[float] = None,
    basic_fatigue_only: bool = False,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
    outlier_dimensions: Sequence[str] = ("diff", "mean"),
    outlier_threshold: float = 3.5,
    participants: Optional[pd.DataFrame] = None,
    participants_code_col: str = "participant_code",
    participants_id_col: str = "ID",
    participant_id_col: str = "participant_id",
    participant_id_label_col: str = "participant_id_label",
    n_boot: int = 2000,
) -> dict[str, pd.DataFrame]:
    """Run audit, remove flagged pairs, and recompute reliability."""
    selected_reliability = filter_reliability_features(
        reliability_df,
        feature_keys=feature_keys,
        source_table=source_table,
        min_icc=min_icc,
        max_icc=max_icc,
        min_cv_pct=min_cv_pct,
        max_cv_pct=max_cv_pct,
        basic_fatigue_only=basic_fatigue_only,
        include_keywords=include_keywords,
        exclude_keywords=exclude_keywords,
    )
    selected_feature_keys = selected_reliability["feature_key"].astype(str).tolist()

    outlier_audit = study1_rel_plots.flag_reliability_outliers(
        wide_df,
        feature_keys=selected_feature_keys,
        dimensions=outlier_dimensions,
        threshold=outlier_threshold,
        flagged_only=False,
    )
    if participants is not None and not outlier_audit.empty:
        outlier_audit = study1_rel_plots.attach_participant_ids(
            outlier_audit,
            participants,
            participants_code_col=participants_code_col,
            participants_id_col=participants_id_col,
            output_id_col=participant_id_col,
            output_label_col=participant_id_label_col,
        )
    flagged_outliers = (
        outlier_audit[outlier_audit["is_outlier"]].copy()
        if not outlier_audit.empty
        else pd.DataFrame()
    )
    cleaned_long = remove_outliers_from_long(long_df, outlier_audit)
    cleaned_reliability, cleaned_wide = study1_reliability.reliability_from_long(
        cleaned_long,
        n_boot=n_boot,
    )

    cleaned_selected_reliability = filter_reliability_features(
        cleaned_reliability,
        feature_keys=selected_feature_keys,
        source_table=source_table,
        min_icc=None,
        max_icc=None,
        min_cv_pct=None,
        max_cv_pct=None,
        basic_fatigue_only=basic_fatigue_only,
        include_keywords=include_keywords,
        exclude_keywords=exclude_keywords,
    )

    summary_group_cols = [
        col
        for col in ["feature_key", "feature", "source_table", "variable", "metric", "metric_label"]
        if col in flagged_outliers.columns
    ]
    removed_summary = pd.DataFrame()
    if not flagged_outliers.empty and summary_group_cols:
        summary_aggs = {
            "n_outliers_removed": ("name_code", "nunique"),
            "removed_participants": (
                "name_code",
                lambda s: ", ".join(sorted(s.dropna().astype(str).unique())),
            ),
        }
        if "sex" in flagged_outliers.columns:
            summary_aggs["removed_sex"] = (
                "sex",
                lambda s: ", ".join(sorted(s.dropna().astype(str).unique())),
            )
        if participant_id_label_col in flagged_outliers.columns:
            summary_aggs["removed_participant_ids"] = (
                participant_id_label_col,
                lambda s: ", ".join(sorted(s.dropna().astype(str).unique())),
            )
        removed_summary = (
            flagged_outliers.groupby(summary_group_cols, dropna=False)
            .agg(**summary_aggs)
            .reset_index()
        )

    return {
        "selected_reliability": selected_reliability,
        "outlier_audit": outlier_audit,
        "flagged_outliers": flagged_outliers,
        "removed_summary": removed_summary,
        "cleaned_long": cleaned_long,
        "cleaned_reliability": cleaned_reliability,
        "cleaned_wide": cleaned_wide,
        "cleaned_selected_reliability": cleaned_selected_reliability,
    }


def save_outlier_sensitivity_outputs(
    sensitivity: dict[str, pd.DataFrame],
    output_dir: str | Path,
    *,
    prefix: str = "outlier_sensitivity",
) -> None:
    """Save all outlier-sensitivity outputs and print paths."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, df in sensitivity.items():
        if not isinstance(df, pd.DataFrame):
            continue
        path = out_dir / f"{prefix}_{name}.csv"
        df.to_csv(path, index=False)
        print(f"Saved {name}: {path}")
