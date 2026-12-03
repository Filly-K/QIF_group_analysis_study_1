"""Phenotype feature extraction for Study 1 QIF reliability analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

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

NON_FEATURE_COLS = set(
    ID_COLS
    + [
        "source_csv",
        "source_file",
        "source_row",
        "Replicate",
        "Set",
    ]
)


FT_UT_FEATURES = [
    "UT Torque (Nm)",
    "RTD 10-90 (Nm/s)",
    "RTD 20-80 (Nm/s)",
    "RTD Peak (10-90%) (Nm/s)",
    "RTD Peak (20-80%) (Nm/s)",
    "Relaxation 1/2 time (ms)",
    "Half relaxation (Nm)",
    "RTR Full (Nm/s)",
]


def _available_id_cols(df: pd.DataFrame) -> List[str]:
    return [col for col in ID_COLS if col in df.columns]


def _numeric_feature_columns(
    df: pd.DataFrame,
    *,
    preferred: Optional[Sequence[str]] = None,
) -> List[str]:
    if preferred is not None:
        return [col for col in preferred if col in df.columns]
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    return [col for col in numeric if col not in NON_FEATURE_COLS]


def _long_from_wide_features(
    df: pd.DataFrame,
    *,
    source_table: str,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    id_cols = _available_id_cols(df)
    value_cols = [col for col in feature_columns if col in df.columns]
    if not value_cols:
        return pd.DataFrame()

    out = df.loc[:, id_cols + value_cols].melt(
        id_vars=id_cols,
        value_vars=value_cols,
        var_name="feature",
        value_name="value",
    )
    out["source_table"] = source_table
    out["feature_key"] = (
        out["source_table"].astype(str) + "__" + out["feature"].astype(str)
    )
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    return out


def phenotype_from_ft_ut_mean(
    merged_ft_ut_mean_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Extract resting twitch phenotype features from the MEAN replicate row."""
    df = merged_ft_ut_mean_summary.copy()
    if "Replicate" in df.columns:
        df = df[df["Replicate"].astype(str).str.upper().eq("MEAN")].copy()
    return _long_from_wide_features(
        df,
        source_table="FT_UT_mean",
        feature_columns=FT_UT_FEATURES,
    )


def phenotype_from_ft_ut_best(
    merged_ft_ut_best: pd.DataFrame,
) -> pd.DataFrame:
    """Extract resting twitch phenotype features from the best replicate row."""
    return _long_from_wide_features(
        merged_ft_ut_best,
        source_table="FT_UT_best",
        feature_columns=FT_UT_FEATURES,
    )


def aggregate_resting_mwave_sets(
    merged_ft_ut_mwave: pd.DataFrame,
    *,
    agg: str = "mean",
) -> pd.DataFrame:
    """Aggregate resting M-wave replicate sets within participant and visit."""
    if agg != "mean":
        raise ValueError("Only agg='mean' is currently supported.")
    id_cols = _available_id_cols(merged_ft_ut_mwave)
    feature_cols = _numeric_feature_columns(merged_ft_ut_mwave)
    grouped = (
        merged_ft_ut_mwave[id_cols + feature_cols]
        .groupby(id_cols, dropna=False, as_index=False)
        .mean(numeric_only=True)
    )
    grouped["mwave_set_agg"] = agg
    return grouped


def phenotype_from_ft_ut_mwave(
    merged_ft_ut_mwave: pd.DataFrame,
    *,
    agg: str = "mean",
) -> pd.DataFrame:
    """Extract resting M-wave phenotype features after within-visit set averaging."""
    aggregated = aggregate_resting_mwave_sets(merged_ft_ut_mwave, agg=agg)
    feature_cols = _numeric_feature_columns(aggregated)
    return _long_from_wide_features(
        aggregated,
        source_table=f"FT_UT_M_wave_{agg}",
        feature_columns=feature_cols,
    )


def build_phenotype_features(
    dfs: Mapping[str, pd.DataFrame],
    *,
    include_mean: bool = True,
    include_best: bool = True,
    include_mwave: bool = True,
) -> pd.DataFrame:
    """Build a tidy long phenotype-feature table from imported Study 1 dataframes."""
    frames: List[pd.DataFrame] = []

    if include_mean:
        key = "MERGED_FT_UT_results_with_mean_SUMMARY"
        if key not in dfs:
            raise KeyError(f"Missing dataframe: {key}")
        frames.append(phenotype_from_ft_ut_mean(dfs[key]))

    if include_best:
        key = "MERGED_FT_UT_best_replicate_results"
        if key not in dfs:
            raise KeyError(f"Missing dataframe: {key}")
        frames.append(phenotype_from_ft_ut_best(dfs[key]))

    if include_mwave:
        key = "MERGED_FT_UT_M_wave_complete_results_with_full_metrics"
        if key not in dfs:
            raise KeyError(f"Missing dataframe: {key}")
        frames.append(phenotype_from_ft_ut_mwave(dfs[key]))

    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["value"]).reset_index(drop=True)
    return out


def phenotype_feature_inventory(phenotype_long: pd.DataFrame) -> pd.DataFrame:
    """Summarise phenotype-feature coverage by source table and visit."""
    if phenotype_long.empty:
        return phenotype_long.copy()
    return (
        phenotype_long.groupby(["source_table", "feature_key", "feature", "visit"])
        .agg(
            n_rows=("value", "size"),
            n_participants=("name_code", "nunique"),
            mean=("value", "mean"),
            sd=("value", "std"),
        )
        .reset_index()
    )


def save_phenotype_outputs(
    phenotype_long: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str = "phenotype",
) -> None:
    """Save phenotype long table and inventory."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    phenotype_long.to_csv(out_dir / f"{prefix}_features_long.csv", index=False)
    phenotype_feature_inventory(phenotype_long).to_csv(
        out_dir / f"{prefix}_feature_inventory.csv",
        index=False,
    )

