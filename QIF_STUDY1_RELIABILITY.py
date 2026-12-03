"""Reusable Study 1 test-retest reliability statistics."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from scipy import stats
except ImportError:  # pragma: no cover - notebook env is expected to have scipy
    stats = None


POSITION_CONTRASTS = (
    ("Baseline to Second Last", "Baseline", "Second Last"),
    ("Baseline to Last", "Baseline", "Last"),
    ("Second Last to Last", "Second Last", "Last"),
)

SET_POSITION_CONTRASTS = (
    ("First QIF Set to Second Last", "First QIF Set", "Second Last"),
    ("First QIF Set to Last", "First QIF Set", "Last"),
    ("Second Last to Last", "Second Last", "Last"),
)


def _feature_key_token(value: object) -> str:
    # Percentage drift and absolute drift must never share a pivot key.
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value).replace("%", "pct")).strip("_")


def prepare_reliability_features(
    long_df: pd.DataFrame,
    *,
    remove_common: bool = True,
    add_position_contrasts: bool = True,
) -> pd.DataFrame:
    """Remove Common endpoints and append aligned absolute contrasts."""
    if long_df is None or long_df.empty:
        return long_df.copy()
    out = long_df.copy()
    searchable = [
        column for column in (
            "feature", "feature_key", "metric", "metric_label", "source_column"
        ) if column in out.columns
    ]
    if remove_common and searchable:
        common = pd.Series(False, index=out.index)
        for column in searchable:
            common |= out[column].astype(str).str.contains(
                "Common", case=False, regex=False, na=False
            )
        out = out.loc[~common].copy()

    out["feature_class"] = "ordinal"
    out["contrast"] = pd.NA
    if not add_position_contrasts or "value" not in out.columns:
        return out.reset_index(drop=True)

    contrast_rows: list[pd.Series] = []
    if "metric" in out.columns:
        normalized_metric = (
            out["metric"].astype(str).str.lower()
            .str.replace(r"[^a-z0-9]+", "", regex=True)
        )
        named_position = normalized_metric.map({
            "baseline": "Baseline",
            "secondlast": "Second Last",
            "final": "Last",
            "last": "Last",
        })
        named_rows = out.loc[named_position.notna()].copy()
        if not named_rows.empty:
            named_rows["_aligned_position"] = named_position.loc[named_rows.index]
            group_cols = [
                column for column in ("visit", "name_code", "source_table", "variable")
                if column in named_rows.columns
            ]
            reconstructable_sources: set[str] = set()
            if {"visit", "name_code"}.issubset(group_cols):
                for _, group in named_rows.groupby(group_cols, observed=True, dropna=False):
                    values = group.groupby("_aligned_position", observed=True)["value"].mean()
                    if not {"Baseline", "Second Last", "Last"}.issubset(values.index):
                        continue
                    if "source_table" in group:
                        reconstructable_sources.add(str(group["source_table"].iloc[0]))
                    representative = group.iloc[0].copy()
                    for label, earlier, later in POSITION_CONTRASTS:
                        row = representative.copy()
                        row["value"] = values[later] - values[earlier]
                        row["metric"] = "Absolute Change"
                        row["metric_label"] = "Absolute Change"
                        variable = str(row.get("variable", "Measure"))
                        row["feature"] = f"{variable} | {label}"
                        source = str(row.get("source_table", "reliability"))
                        row["feature_key"] = (
                            f"{source}__{_feature_key_token(variable)}__"
                            f"{_feature_key_token(label)}"
                        )
                        row["feature_class"] = "contrast"
                        row["contrast"] = label
                        contrast_rows.append(row)
            if reconstructable_sources and "source_table" in out.columns:
                legacy = (
                    out["source_table"].astype(str).isin(reconstructable_sources)
                    & normalized_metric.str.contains("change", regex=False, na=False)
                )
                out = out.loc[~legacy].copy()

    if "set_id" in out.columns:
        set_rows = out.copy()
        set_rows["_set_number"] = pd.to_numeric(set_rows["set_id"], errors="coerce")
        set_rows = set_rows.loc[set_rows["_set_number"].gt(0)].copy()
        group_cols = [
            column for column in ("visit", "name_code", "source_table", "variable", "metric")
            if column in set_rows.columns
        ]
        if {"visit", "name_code"}.issubset(group_cols):
            for _, group in set_rows.groupby(group_cols, observed=True, dropna=False):
                sets = np.sort(group["_set_number"].dropna().unique())
                if len(sets) < 2:
                    continue
                position_sets = {
                    "First QIF Set": sets[0],
                    "Second Last": sets[-2],
                    "Last": sets[-1],
                }
                values = {
                    position: pd.to_numeric(
                        group.loc[group["_set_number"].eq(set_number), "value"],
                        errors="coerce",
                    ).mean()
                    for position, set_number in position_sets.items()
                }
                if not all(np.isfinite(value) for value in values.values()):
                    continue
                representative = group.iloc[0].copy()
                for label, earlier, later in SET_POSITION_CONTRASTS:
                    row = representative.copy()
                    row["value"] = values[later] - values[earlier]
                    row["set_id"] = pd.NA
                    variable = str(row.get("variable", "EMG"))
                    metric = str(row.get("metric", "Measure"))
                    row["feature"] = f"{variable} | {label}"
                    source = str(row.get("source_table", "reliability"))
                    row["feature_key"] = (
                        f"{source}__{_feature_key_token(variable)}__"
                        f"{_feature_key_token(metric)}__{_feature_key_token(label)}"
                    )
                    row["metric_label"] = metric
                    row["feature_class"] = "contrast"
                    row["contrast"] = label
                    contrast_rows.append(row)

    if contrast_rows:
        out = pd.concat([out, pd.DataFrame(contrast_rows)], ignore_index=True, sort=False)
    return out.drop(columns=["_aligned_position", "_set_number"], errors="ignore").reset_index(drop=True)


def _clean_numeric_pair(v1: pd.Series, v2: pd.Series) -> pd.DataFrame:
    pair = pd.DataFrame({"V1": pd.to_numeric(v1, errors="coerce"), "V2": pd.to_numeric(v2, errors="coerce")})
    pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
    return pair


def paired_wide_from_long(
    long_df: pd.DataFrame,
    *,
    id_col: str = "name_code",
    visit_col: str = "visit",
    feature_col: str = "feature_key",
    value_col: str = "value",
) -> pd.DataFrame:
    """Pivot tidy long features to one row per participant-feature with V1 and V2."""
    required = [id_col, visit_col, feature_col, value_col]
    missing = [col for col in required if col not in long_df.columns]
    if missing:
        raise KeyError(f"long_df missing required columns: {missing}")

    metadata_cols = [
        col
        for col in [
            "sex",
            "age",
            "height",
            "weight",
            "background type",
            "source_table",
            "feature",
            "variable",
            "metric",
            "metric_label",
            "feature_class",
            "contrast",
        ]
        if col in long_df.columns
    ]
    value_wide = long_df.pivot_table(
        index=[id_col, feature_col],
        columns=visit_col,
        values=value_col,
        aggfunc="mean",
    ).reset_index()

    metadata = (
        long_df[[id_col, feature_col] + metadata_cols]
        .drop_duplicates([id_col, feature_col])
        .reset_index(drop=True)
    )
    out = metadata.merge(value_wide, on=[id_col, feature_col], how="right")
    out.columns.name = None
    return out


def _anova_mean_squares(pair: pd.DataFrame) -> dict:
    """Return two-way repeated-measures ANOVA mean squares for n subjects x k visits."""
    data = pair[["V1", "V2"]].to_numpy(dtype=float)
    n, k = data.shape
    grand = data.mean()
    row_means = data.mean(axis=1)
    col_means = data.mean(axis=0)

    ss_rows = k * np.sum((row_means - grand) ** 2)
    ss_cols = n * np.sum((col_means - grand) ** 2)
    ss_total = np.sum((data - grand) ** 2)
    ss_error = ss_total - ss_rows - ss_cols

    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    return {
        "n": n,
        "k": k,
        "ms_subject": ms_rows,
        "ms_visit": ms_cols,
        "ms_error": ms_error,
    }


def icc_mixed_absolute_single(pair: pd.DataFrame) -> float:
    """Two-way mixed-effects, single-measure, absolute-agreement ICC."""
    if len(pair) < 3:
        return np.nan
    ms = _anova_mean_squares(pair)
    n = ms["n"]
    k = ms["k"]
    numerator = ms["ms_subject"] - ms["ms_error"]
    denominator = (
        ms["ms_subject"]
        + (k - 1) * ms["ms_error"]
        + (k * (ms["ms_visit"] - ms["ms_error"]) / n)
    )
    return numerator / denominator if denominator != 0 else np.nan


def icc_mixed_consistency_single(pair: pd.DataFrame) -> float:
    """Two-way mixed-effects, single-measure, consistency ICC."""
    if len(pair) < 3:
        return np.nan
    ms = _anova_mean_squares(pair)
    numerator = ms["ms_subject"] - ms["ms_error"]
    denominator = ms["ms_subject"] + (ms["k"] - 1) * ms["ms_error"]
    return numerator / denominator if denominator != 0 else np.nan


def bootstrap_icc_ci(
    pair: pd.DataFrame,
    *,
    n_boot: int = 2000,
    ci: float = 0.95,
    random_state: int = 42,
) -> Tuple[float, float]:
    """Bootstrap CI for mixed absolute single-measure ICC."""
    if len(pair) < 4 or n_boot <= 0:
        return (np.nan, np.nan)

    rng = np.random.default_rng(random_state)
    values = []
    n = len(pair)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot = pair.iloc[idx].reset_index(drop=True)
        value = icc_mixed_absolute_single(boot)
        if np.isfinite(value):
            values.append(value)
    if not values:
        return (np.nan, np.nan)
    alpha = 1 - ci
    return (
        float(np.quantile(values, alpha / 2)),
        float(np.quantile(values, 1 - alpha / 2)),
    )


def _nonnegative(value: float) -> float:
    """Floor finite reliability estimates at zero for reporting."""
    return max(float(value), 0.0) if np.isfinite(value) else np.nan


def paired_difference_test(pair: pd.DataFrame, *, alpha: float = 0.05) -> dict:
    """Run Shapiro on differences, then paired t-test or Wilcoxon."""
    diff = pair["V2"] - pair["V1"]
    n = len(diff)
    if stats is None:
        return {
            "diff_shapiro_w": np.nan,
            "diff_shapiro_p": np.nan,
            "diff_normal": np.nan,
            "paired_test": "scipy_unavailable",
            "paired_stat": np.nan,
            "paired_p": np.nan,
        }
    if n < 3:
        return {
            "diff_shapiro_w": np.nan,
            "diff_shapiro_p": np.nan,
            "diff_normal": np.nan,
            "paired_test": "insufficient_n",
            "paired_stat": np.nan,
            "paired_p": np.nan,
        }

    shapiro_w, shapiro_p = stats.shapiro(diff)
    normal = bool(shapiro_p >= alpha)
    if normal:
        test = stats.ttest_rel(pair["V2"], pair["V1"], nan_policy="omit")
        test_name = "paired_t"
        stat = float(test.statistic)
        p_value = float(test.pvalue)
    else:
        try:
            test = stats.wilcoxon(pair["V2"], pair["V1"], zero_method="wilcox")
            test_name = "wilcoxon"
            stat = float(test.statistic)
            p_value = float(test.pvalue)
        except ValueError:
            test_name = "wilcoxon_unavailable"
            stat = np.nan
            p_value = np.nan

    return {
        "diff_shapiro_w": float(shapiro_w),
        "diff_shapiro_p": float(shapiro_p),
        "diff_normal": normal,
        "paired_test": test_name,
        "paired_stat": stat,
        "paired_p": p_value,
    }


def reliability_for_pair(
    pair: pd.DataFrame,
    *,
    feature_key: str,
    feature: Optional[str] = None,
    source_table: Optional[str] = None,
    variable: Optional[str] = None,
    metric: Optional[str] = None,
    metric_label: Optional[str] = None,
    feature_class: Optional[str] = None,
    contrast: Optional[str] = None,
    alpha: float = 0.05,
    n_boot: int = 2000,
) -> dict:
    """Compute reliability and paired-comparison statistics for one V1/V2 pair."""
    pair = _clean_numeric_pair(pair["V1"], pair["V2"])
    n = len(pair)
    if n < 3:
        return {
            "feature_key": feature_key,
            "feature": feature,
            "source_table": source_table,
            "variable": variable,
            "metric": metric,
            "metric_label": metric_label,
            "feature_class": feature_class,
            "contrast": contrast,
            "n": n,
            "error": "insufficient_complete_pairs",
        }

    v1 = pair["V1"]
    v2 = pair["V2"]
    diff = v2 - v1
    mean_pair = pair.mean(axis=1)
    grand_mean = pair.to_numpy().mean()

    icc_abs_raw = icc_mixed_absolute_single(pair)
    icc_consistency_raw = icc_mixed_consistency_single(pair)
    icc_ci_low_raw, icc_ci_high_raw = bootstrap_icc_ci(pair, n_boot=n_boot)
    icc_abs = _nonnegative(icc_abs_raw)
    icc_consistency = _nonnegative(icc_consistency_raw)
    icc_ci_low = _nonnegative(icc_ci_low_raw)
    icc_ci_high = _nonnegative(icc_ci_high_raw)

    ms = _anova_mean_squares(pair)
    sem = float(np.sqrt(ms["ms_error"])) if ms["ms_error"] >= 0 else np.nan
    denominator_mean = abs(grand_mean)
    sem_pct = float(sem / denominator_mean * 100) if denominator_mean != 0 else np.nan
    sd_diff = float(diff.std(ddof=1))
    typical_error = sd_diff / np.sqrt(2)
    cv_pct = float(typical_error / denominator_mean * 100) if denominator_mean != 0 else np.nan
    mdc95 = float(1.96 * np.sqrt(2) * sem) if np.isfinite(sem) else np.nan
    mdc95_pct = float(mdc95 / denominator_mean * 100) if denominator_mean != 0 else np.nan

    comparison = paired_difference_test(pair, alpha=alpha)

    return {
        "feature_key": feature_key,
        "feature": feature,
        "source_table": source_table,
        "variable": variable,
        "metric": metric,
        "metric_label": metric_label,
        "feature_class": feature_class,
        "contrast": contrast,
        "n": n,
        "V1_mean": float(v1.mean()),
        "V1_sd": float(v1.std(ddof=1)),
        "V2_mean": float(v2.mean()),
        "V2_sd": float(v2.std(ddof=1)),
        "mean_all": float(grand_mean),
        "mean_difference_V2_minus_V1": float(diff.mean()),
        "sd_difference": sd_diff,
        "loa_lower": float(diff.mean() - 1.96 * sd_diff),
        "loa_upper": float(diff.mean() + 1.96 * sd_diff),
        "mean_absolute_difference": float(diff.abs().mean()),
        "icc_mixed_absolute_single": icc_abs,
        "icc_mixed_absolute_ci95_low_boot": icc_ci_low,
        "icc_mixed_absolute_ci95_high_boot": icc_ci_high,
        "icc_mixed_consistency_single": icc_consistency,
        "icc_mixed_absolute_single_raw": float(icc_abs_raw),
        "icc_mixed_absolute_ci95_low_boot_raw": icc_ci_low_raw,
        "icc_mixed_absolute_ci95_high_boot_raw": icc_ci_high_raw,
        "icc_mixed_consistency_single_raw": float(icc_consistency_raw),
        "sem": sem,
        "sem_pct": sem_pct,
        "typical_error": float(typical_error),
        "cv_pct": cv_pct,
        "mdc95": mdc95,
        "mdc95_pct": mdc95_pct,
        **comparison,
        "error": "",
    }


def reliability_from_long(
    long_df: pd.DataFrame,
    *,
    feature_col: str = "feature_key",
    value_col: str = "value",
    n_boot: int = 2000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute reliability for every feature in a tidy long V1/V2 dataframe."""
    long_df = prepare_reliability_features(long_df)
    wide = paired_wide_from_long(
        long_df,
        feature_col=feature_col,
        value_col=value_col,
    )
    rows: List[dict] = []
    for feature_key, group in wide.groupby(feature_col, dropna=False):
        feature = group["feature"].dropna().iloc[0] if "feature" in group and group["feature"].notna().any() else feature_key
        source_table = (
            group["source_table"].dropna().iloc[0]
            if "source_table" in group and group["source_table"].notna().any()
            else None
        )
        variable = (
            group["variable"].dropna().iloc[0]
            if "variable" in group and group["variable"].notna().any()
            else None
        )
        metric = (
            group["metric"].dropna().iloc[0]
            if "metric" in group and group["metric"].notna().any()
            else None
        )
        metric_label = (
            group["metric_label"].dropna().iloc[0]
            if "metric_label" in group and group["metric_label"].notna().any()
            else None
        )
        feature_class = (
            group["feature_class"].dropna().iloc[0]
            if "feature_class" in group and group["feature_class"].notna().any()
            else "ordinal"
        )
        contrast = (
            group["contrast"].dropna().iloc[0]
            if "contrast" in group and group["contrast"].notna().any()
            else None
        )
        rows.append(
            reliability_for_pair(
                group,
                feature_key=str(feature_key),
                feature=str(feature),
                source_table=source_table,
                variable=variable,
                metric=metric,
                metric_label=metric_label,
                feature_class=feature_class,
                contrast=contrast,
                n_boot=n_boot,
            )
        )
    return pd.DataFrame(rows), wide


def aligned_set_position_reliability(
    long_df: pd.DataFrame,
    *,
    variable: Optional[str] = None,
    variable_names: Optional[Sequence[str]] = None,
    variable_pattern: Optional[str] = None,
    metric_names: Optional[Sequence[str]] = None,
    metric_pattern: Optional[str] = None,
    n_boot: int = 1000,
    min_eligible_sets: int = 4,
) -> Mapping[str, pd.DataFrame]:
    """Compute reliability at participant-aligned QIF set positions.

    Each participant-visit series is reduced to First, Second, Second Last,
    and Last QIF Set. The standard reliability preparation then appends the
    prespecified First-to-Second-Last, First-to-Last, and terminal contrasts.
    Variables can be selected by one exact ``variable``, multiple exact
    ``variable_names``, or a regular-expression ``variable_pattern``. Use
    either exact ``metric_names`` or a regular-expression ``metric_pattern``
    to define the focused metric family.
    """
    if min_eligible_sets < 2:
        raise ValueError("At least two eligible sets are required for aligned contrasts.")
    required = {
        "visit", "name_code", "source_table", "variable", "metric",
        "set_id", "value",
    }
    missing = sorted(required.difference(long_df.columns))
    if missing:
        raise KeyError(f"Aligned-position reliability columns missing: {missing}")
    if metric_names is None and metric_pattern is None:
        raise ValueError("Provide metric_names or metric_pattern.")
    if variable is None and variable_names is None and variable_pattern is None:
        raise ValueError(
            "Provide variable, variable_names, or variable_pattern."
        )

    variable_text = long_df["variable"].fillna("").astype(str)
    variable_mask = pd.Series(False, index=long_df.index)
    if variable is not None:
        variable_mask |= variable_text.eq(str(variable))
    if variable_names is not None:
        variable_mask |= variable_text.isin(
            [str(value) for value in variable_names]
        )
    if variable_pattern is not None:
        variable_mask |= variable_text.str.contains(
            variable_pattern,
            case=False,
            regex=True,
            na=False,
        )
    focused = long_df.loc[variable_mask].copy()
    metric_text = focused["metric"].fillna("").astype(str)
    metric_mask = pd.Series(False, index=focused.index)
    if metric_names is not None:
        metric_mask |= metric_text.isin([str(value) for value in metric_names])
    if metric_pattern is not None:
        metric_mask |= metric_text.str.contains(
            metric_pattern,
            case=False,
            regex=True,
            na=False,
        )
    focused = focused.loc[metric_mask].copy()
    focused["_source_set_number"] = pd.to_numeric(
        focused["set_id"], errors="coerce"
    )
    focused = focused.dropna(
        subset=["visit", "name_code", "_source_set_number", "value"]
    )

    aligned_rows: list[pd.Series] = []
    group_columns = [
        "visit", "name_code", "source_table", "variable", "metric",
    ]
    for _, group in focused.groupby(
        group_columns, observed=True, dropna=False
    ):
        available_sets = np.sort(group["_source_set_number"].unique())
        if len(available_sets) < min_eligible_sets:
            continue
        positions = (
            ("First QIF Set", available_sets[0], 1),
            ("Second QIF Set", available_sets[1], 2),
            ("Second Last QIF Set", available_sets[-2], 3),
            ("Last QIF Set", available_sets[-1], 4),
        )
        for position, source_set, aligned_set in positions:
            position_rows = group.loc[
                group["_source_set_number"].eq(source_set)
            ]
            if position_rows.empty:
                continue
            row = position_rows.iloc[0].copy()
            row["value"] = pd.to_numeric(
                position_rows["value"], errors="coerce"
            ).mean()
            row["set_id"] = aligned_set
            row["source_set_id"] = source_set
            row["aligned_position"] = position
            metric_label = str(row.get("metric_label", row["metric"]))
            row["feature"] = (
                f"{row['variable']} {metric_label} | {position}"
            )
            row["feature_key"] = (
                f"{row['source_table']}__aligned_positions__"
                f"{_feature_key_token(row['variable'])}__"
                f"{_feature_key_token(row['metric'])}__"
                f"{_feature_key_token(position)}"
            )
            aligned_rows.append(row)

    aligned_long = pd.DataFrame(aligned_rows).drop(
        columns=["_source_set_number"], errors="ignore"
    )
    if aligned_long.empty:
        variable_description = (
            variable
            or variable_pattern
            or ", ".join(str(value) for value in variable_names or [])
        )
        raise ValueError(
            f"No rows could be aligned for variable selection "
            f"{variable_description!r}."
        )
    reliability, wide = reliability_from_long(
        aligned_long,
        n_boot=n_boot,
    )

    def aligned_plot_label(row: pd.Series) -> str:
        """Place the signal and drift type before the aligned position."""
        variable_text = str(row.get("variable", "")).strip()
        metric_text = str(row.get("metric", "")).strip()
        position = row.get("contrast")
        if pd.isna(position) or not str(position).strip():
            feature_text = str(row.get("feature", ""))
            position = (
                feature_text.rsplit(" | ", 1)[-1]
                if " | " in feature_text
                else ""
            )

        if variable_text.lower() == "smo2":
            feature_text = str(row.get("feature", ""))
            metric_label_text = str(row.get("metric_label", ""))
            identity_text = " ".join(
                (metric_text, metric_label_text, feature_text)
            ).lower()
            measure = (
                "SmO2 Linear Trend"
                if "slope" in identity_text or "linear trend" in identity_text
                else "Mean SmO2"
            )
            return f"{measure} | {position}" if position else measure

        if not variable_text.lower().startswith("bipolar emg"):
            return str(row.get("feature", ""))

        signal = re.sub(
            r"^Bipolar EMG\s*", "", variable_text, flags=re.IGNORECASE
        ).strip()
        if not signal:
            signal = metric_text
            drift_type = ""
        else:
            drift_type = ""
            match = re.search(
                r"\s+Delta\s+(10|Half)$", signal, flags=re.IGNORECASE
            )
            if match:
                drift_type = f"Delta {match.group(1)}"
                signal = signal[:match.start()].strip()
            elif metric_text in {"Δ10", "ΔHalf"}:
                drift_type = metric_text.replace("Δ", "Delta ")

        signal_labels = {
            "MPF": "MPF",
            "Mean Power Frequency": "MPF",
            "Higher": "Higher Bands",
            "Lower": "Lower Bands",
            "B1": "Band 1",
            "B2": "Band 2",
            "B3": "Band 3",
            "B4": "Band 4",
            "B5": "Band 5",
        }
        signal = signal_labels.get(signal, signal)
        if metric_text == "%":
            drift_type = f"{drift_type} (%)".strip()
        measure = " ".join(
            value for value in (signal, drift_type) if value
        )
        return f"{measure} | {position}" if position else measure

    reliability["plot_label"] = reliability.apply(
        aligned_plot_label, axis=1
    )
    return {
        "long": aligned_long,
        "reliability": reliability,
        "wide": wide,
    }


def bland_altman_points(
    wide_df: pd.DataFrame,
    *,
    feature_key: str,
    feature_col: str = "feature_key",
    id_col: str = "name_code",
) -> pd.DataFrame:
    """Return participant-level Bland-Altman points for one feature."""
    df = wide_df[wide_df[feature_col].astype(str).eq(str(feature_key))].copy()
    pair = _clean_numeric_pair(df["V1"], df["V2"])
    df = df.loc[pair.index].copy()
    df["ba_mean"] = pair[["V1", "V2"]].mean(axis=1)
    df["ba_diff_V2_minus_V1"] = pair["V2"] - pair["V1"]
    return df


def save_reliability_outputs(
    reliability_df: pd.DataFrame,
    wide_df: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str = "reliability",
) -> None:
    """Save reliability summary and paired wide table."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reliability_df.to_csv(out_dir / f"{prefix}_summary.csv", index=False)
    wide_df.to_csv(out_dir / f"{prefix}_paired_wide.csv", index=False)
