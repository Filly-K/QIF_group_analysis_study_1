"""Visualisation helpers for Study 1 reliability outputs."""

from __future__ import annotations

import re
import hashlib
import textwrap
from pathlib import Path
from typing import Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

try:
    from scipy import stats
except ImportError:  # pragma: no cover - notebook env is expected to have scipy
    stats = None


def _ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def safe_filename(text: str, *, max_length: int = 92) -> str:
    safe = re.sub(r'[\\/*?:"<>|()\[\]{}% ]+', "_", str(text))
    safe = safe.strip("_")
    if len(safe) <= max_length:
        return safe
    digest = hashlib.sha1(safe.encode("utf-8")).hexdigest()[:8]
    return f"{safe[: max_length - 9].rstrip('_')}_{digest}"


def _safe_plot_path(parent: str | Path, prefix: str, feature_key: str) -> Path:
    """Build a unique plot path while staying clear of Windows path limits."""
    parent = Path(parent)
    suffix = ".png"
    # PIL/open can surface Windows path-length failures as FileNotFoundError.
    # Keep comfortably under the classic 260-character limit.
    max_path_length = 240
    fixed_length = len(str(parent)) + 1 + len(prefix) + 1 + len(suffix)
    available = max_path_length - fixed_length
    filename_length = max(28, min(92, available))
    filename = f"{prefix}_{safe_filename(feature_key, max_length=filename_length)}{suffix}"
    return parent / filename


def _display_or_close(fig, *, display_plot: bool = True) -> None:
    if display_plot:
        plt.show()
    else:
        plt.close(fig)


def _save_figure(fig, path: Path) -> None:
    """Save a figure and print the path for notebook manuscript workflow."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    print(f"Saved plot: {path}")


RELIABILITY_CLASSES = [
    ("Poor", 0.00, 0.50, "#c95f5f"),
    ("Moderate", 0.50, 0.75, "#d7a84f"),
    ("Good", 0.75, 0.90, "#5f9f7a"),
    ("Excellent", 0.90, 1.01, "#2f6f73"),
]

SEX_COLORS = {
    "F": "plum",
    "M": "steelblue",
}

SEX_LABELS = {
    "F": "Female",
    "M": "Male",
}

BASIC_FATIGUE_METRICS = {
    "Baseline",
    "Final",
    "SecondLast",
    "Abs_Change",
    "Pct_Change",
    "Abs_Change_Last2",
    "Pct_Change_Last2",
    "Slope",
}

COMMON_ENDPOINT_METRICS = {
    "CommonLast",
    "CommonSecondLast",
    "Abs_Change_CommonLast",
    "Pct_Change_CommonLast",
    "Abs_Change_CommonLast2",
    "Pct_Change_CommonLast2",
}

METRIC_DISPLAY_LABELS = {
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
    "Mean SmO2": "Mean",
    "SD SmO2": "SD",
    "CV SmO2 (%)": "CV",
    "Slope SmO2 (%/min)": "Linear Trend",
    "Mean THb": "Mean",
    "SD THb": "SD",
    "CV THb (%)": "CV",
    "Slope THb (%/min)": "Linear Trend",
    "baseline": "Baseline",
    "A": "Amplitude",
    "tau_s": "Tau",
    "C": "Plateau",
    "B1": "Band 1",
    "B2": "Band 2",
    "B3": "Band 3",
    "B4": "Band 4",
    "B5": "Band 5",
    "MPF": "Mean Power Frequency",
    "Lower": "Lower",
    "Higher": "Higher",
}


def reliability_class(icc: float) -> str:
    """Return the conventional reliability class for an ICC value."""
    if not np.isfinite(icc):
        return "Unavailable"
    for label, low, high, _ in RELIABILITY_CLASSES:
        if low <= icc < high:
            return label
    return "Unavailable"


def reliability_color(icc: float) -> str:
    """Return the colour assigned to the conventional ICC reliability class."""
    if not np.isfinite(icc):
        return "#9a9a9a"
    for _, low, high, color in RELIABILITY_CLASSES:
        if low <= icc < high:
            return color
    return "#9a9a9a"


def cv_stability_color(cv_pct: float) -> str:
    """Return the colour assigned to a CV%-based stability category."""
    if not np.isfinite(cv_pct):
        return "#969696"
    if cv_pct <= 10:
        return "#207a55"
    if cv_pct <= 20:
        return "#70a98e"
    if cv_pct <= 30:
        return "#d9ad5b"
    return "#c86565"


def _cv_stability_legend_handles() -> List[Line2D]:
    return [
        Line2D([0], [0], marker="s", linestyle="none", markerfacecolor="#207a55",
               markeredgecolor="none", markersize=8, label="CV <= 10%"),
        Line2D([0], [0], marker="s", linestyle="none", markerfacecolor="#70a98e",
               markeredgecolor="none", markersize=8, label="CV > 10-20%"),
        Line2D([0], [0], marker="s", linestyle="none", markerfacecolor="#d9ad5b",
               markeredgecolor="none", markersize=8, label="CV > 20-30%"),
        Line2D([0], [0], marker="s", linestyle="none", markerfacecolor="#c86565",
               markeredgecolor="none", markersize=8, label="CV > 30%"),
    ]


def _icc_threshold_legend_handles() -> List[Line2D]:
    return [
        Line2D([0], [0], color="#b77b2f", linestyle="--", linewidth=1.0,
               alpha=0.45, label="Moderate: ICC 0.50"),
        Line2D([0], [0], color="#4e8a69", linestyle="--", linewidth=1.0,
               alpha=0.45, label="Good: ICC 0.75"),
        Line2D([0], [0], color="#23595c", linestyle="--", linewidth=1.0,
               alpha=0.45, label="Excellent: ICC 0.90"),
    ]


def _icc_classification_legend_handles() -> List[Line2D]:
    handles = [
        Line2D([0], [0], marker="s", linestyle="none", markerfacecolor=color,
               markeredgecolor="none", markersize=8,
               label=f"{label} ICC ({low:.2f}-{min(high, 1.0):.2f})")
        for label, low, high, color in RELIABILITY_CLASSES
    ]
    handles.extend(_icc_threshold_legend_handles())
    return handles


def _sex_color(value) -> str:
    return SEX_COLORS.get(str(value), "#6f6f6f")


def _sex_legend_handles(df: pd.DataFrame) -> List[Line2D]:
    if "sex" not in df.columns:
        return []
    handles = []
    counts = df["sex"].astype(str).value_counts()
    for sex in ["F", "M"]:
        if df["sex"].astype(str).eq(sex).any():
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="none",
                    markerfacecolor=SEX_COLORS[sex],
                    markeredgecolor="white",
                    markeredgewidth=0.5,
                    markersize=6,
                    label=f"{SEX_LABELS[sex]} (n={int(counts.get(sex, 0))})",
                )
            )
    return handles


def _padded_limits(
    values: Sequence[float],
    *,
    pad_fraction: float = 0.10,
    top_extra_fraction: float = 0.0,
) -> tuple[float, float]:
    finite = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna()
    if finite.empty:
        return (-1.0, 1.0)
    low = float(finite.min())
    high = float(finite.max())
    if low == high:
        pad = abs(low) * pad_fraction if low != 0 else 1.0
    else:
        pad = (high - low) * pad_fraction
    span = high - low if high > low else abs(high) if high != 0 else 1.0
    return (low - pad, high + pad + span * top_extra_fraction)


def _extract_unit(label: str) -> str:
    matches = re.findall(r"\(([^()]+)\)", str(label))
    non_unit_tokens = {
        "mean",
        "peak",
        "max0.2s",
        "max 0.2s",
        "auc",
        "raw",
        "norm to 100 reps",
    }
    for match in reversed(matches):
        token = match.strip()
        if token.lower() not in non_unit_tokens:
            return token
    label_lower = str(label).lower()
    if re.search(r"(?:^|\s)%\s*$", str(label)):
        return "%"
    if label_lower == "tau_s" or " tau" in label_lower:
        return "s"
    if "auc" in label_lower:
        return "mV·ms"
    return ""


def _unit_suffix(unit: str) -> str:
    return f" {unit}" if unit else ""


def _strip_unit(label: str) -> str:
    return re.sub(r"\s*\([^()]+\)\s*$", "", str(label)).strip()


def _strip_specific_unit(label: str, unit: str) -> str:
    """Remove a known unit token while preserving non-unit parentheses."""
    clean = str(label)
    if unit:
        clean = re.sub(rf"\s*\({re.escape(unit)}\)", "", clean)
    return re.sub(r"\s+", " ", clean).strip()


def _metric_unit(metric: str, base_unit: str) -> str:
    metric_text = str(metric).lower().replace("_", " ")
    if metric_text in {"%", "percent"}:
        return "%"
    if "pct change" in metric_text or "percent change" in metric_text:
        return "%"
    if metric_text == "slope" and base_unit:
        return f"{base_unit} per set"
    return base_unit


def _axis_label(label: str, unit: str) -> str:
    clean = _strip_specific_unit(label, unit)
    return f"{clean} ({unit})" if unit else clean


def _prettify_metric_label(label: str) -> str:
    """Convert analysis column labels to manuscript-readable metric labels."""
    raw = str(label).strip()
    unit = _extract_unit(raw)
    no_unit = _strip_specific_unit(raw, unit)

    if "_" in no_unit:
        parts = [part for part in no_unit.split("_") if part]
        if len(parts) >= 3 and parts[1].upper() == "AUC":
            signal = parts[0]
            phase = parts[2]
            phase_label = {
                "First": "First Phase",
                "Second": "Second Phase",
                "Full": "Full Wave",
            }.get(phase, phase)
            return _axis_label(f"{signal} {phase_label} AUC", unit)

        if len(parts) >= 3 and parts[1] == "Amplitude":
            signal = parts[0]
            phase = parts[-1]
            phase_label = {
                "First": "First Phase",
                "Second": "Second Phase",
                "Full": "Full Wave",
            }.get(phase, phase)
            return _axis_label(f"{signal} {phase_label} Amplitude", unit)

    return _axis_label(no_unit.replace("_", " "), unit)


def _is_blank_value(value) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower() in {"", "nan", "none", "nat"}


def _standardize_display_wording(label: str) -> str:
    """Apply manuscript wording that is independent of dataframe column names."""
    if _is_blank_value(label):
        return ""
    clean = str(label)
    clean = clean.replace("Δ", "Delta ")
    clean = re.sub(r"\bDelta\s*Half\b", "Delta Half", clean)
    clean = re.sub(r"\bDelta\s*5\b", "Delta 5", clean)
    clean = re.sub(r"\bDelta\s*10\b", "Delta 10", clean)
    clean = re.sub(r"\bSecondLast\b", "Second Last", clean)
    clean = re.sub(r"\bFinal\b", "Last", clean)
    clean = re.sub(r"\bSlope\b", "Linear Trend", clean)
    return re.sub(r"\s+", " ", clean).strip()


def _metric_display_label(metric: str) -> str:
    if _is_blank_value(metric):
        return ""
    return METRIC_DISPLAY_LABELS.get(
        str(metric),
        _standardize_display_wording(str(metric).replace("_", " ")),
    )


def _remove_trailing_metric_label(label: str, metric_label: str) -> str:
    """Remove a final descriptor so variable parsing does not reorder it."""
    clean = _standardize_display_wording(str(label).strip())
    if not metric_label:
        return clean
    pattern = rf"\s+{re.escape(metric_label)}\s*$"
    return re.sub(pattern, "", clean, flags=re.IGNORECASE).strip()


def _ends_with_metric_label(label: str, metric_label: str) -> bool:
    """Return True when the display label already contains the metric suffix."""
    if not metric_label:
        return False
    clean = _standardize_display_wording(label)
    metric_clean = _standardize_display_wording(metric_label)
    if metric_clean == "%":
        return clean.endswith("%") or clean.endswith("(%)")
    return clean.lower().endswith(metric_clean.lower())


def _ends_with_metric_label_ignoring_units(label: str, metric_label: str) -> bool:
    """Return True when a label already ends with a metric after dropping unit tokens."""
    if not metric_label:
        return False
    label_clean = _standardize_display_wording(label)
    metric_clean = _standardize_display_wording(metric_label)
    metric_unit = _extract_unit(metric_clean)
    label_clean = _strip_specific_unit(label_clean, metric_unit)
    metric_clean = _strip_specific_unit(metric_clean, metric_unit)
    if metric_clean == "%":
        return label_clean.endswith("%") or label_clean.endswith("(%)")
    return label_clean.lower().endswith(metric_clean.lower())


def _contains_metric_label_ignoring_units(label: str, metric_label: str) -> bool:
    """Return True when a complete metric phrase already occurs in a label."""
    if not metric_label:
        return False
    label_clean = _standardize_display_wording(label)
    metric_clean = _standardize_display_wording(metric_label)
    metric_unit = _extract_unit(metric_clean)
    label_clean = _strip_specific_unit(label_clean, metric_unit)
    metric_clean = _strip_specific_unit(metric_clean, metric_unit)
    if metric_clean == "%":
        return "%" in label_clean
    pattern = rf"(?<!\w){re.escape(metric_clean)}(?!\w)"
    return bool(re.search(pattern, label_clean, flags=re.IGNORECASE))


def _plot_label_and_unit(raw_label: str, metric: str = "") -> tuple[str, str]:
    """Return a manuscript label without units plus the single plotting unit."""
    metric = "" if _is_blank_value(metric) else metric
    metric_label = _metric_display_label(metric)
    if _ends_with_metric_label(raw_label, metric_label):
        variable_label = _standardize_display_wording(raw_label)
    else:
        variable_label = _remove_trailing_metric_label(raw_label, metric_label)
    base_unit = _extract_unit(variable_label) or _extract_unit(raw_label) or _extract_unit(metric)
    unit = _metric_unit(metric, base_unit)
    if "_" in str(variable_label):
        label = _prettify_metric_label(variable_label)
    else:
        label = _standardize_display_wording(variable_label)
    label_no_unit = _strip_specific_unit(label, base_unit)
    if metric:
        label_no_unit = label_no_unit.replace("_", " ")
    if metric_label and not _contains_metric_label_ignoring_units(
        label_no_unit, metric_label
    ):
        label_no_unit = f"{label_no_unit} {metric_label}"
    label_no_unit = re.sub(
        r"\bDelta\s+Peak\s+Torque\b",
        "Peak Torque",
        label_no_unit,
        flags=re.IGNORECASE,
    )
    label_no_unit = re.sub(r"\s+%$", " (%)", label_no_unit).strip()
    return label_no_unit, unit


def _format_p(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def _interpret_cohens_d(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    abs_value = abs(value)
    if abs_value < 0.2:
        return "trivial"
    if abs_value < 0.5:
        return "small"
    if abs_value < 0.8:
        return "moderate"
    return "large"


def _interpret_r(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    abs_value = abs(value)
    if abs_value < 0.1:
        return "trivial"
    if abs_value < 0.3:
        return "small"
    if abs_value < 0.5:
        return "moderate"
    return "large"


def _effect_interpretation(effect_label: str, value: float) -> str:
    if effect_label == "r":
        return _interpret_r(value)
    return _interpret_cohens_d(value)


def _paired_effect_and_p(v1: pd.Series, v2: pd.Series) -> tuple[str, float, float]:
    """Return effect label, effect value, and paired-test p-value."""
    diff = pd.to_numeric(v2, errors="coerce") - pd.to_numeric(v1, errors="coerce")
    diff = diff.replace([np.inf, -np.inf], np.nan).dropna()
    if len(diff) < 3:
        return ("d", np.nan, np.nan)

    dz = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) != 0 else np.nan
    if stats is None:
        return ("d", dz, np.nan)

    try:
        _, shapiro_p = stats.shapiro(diff)
    except Exception:
        shapiro_p = np.nan

    if np.isfinite(shapiro_p) and shapiro_p >= 0.05:
        test = stats.ttest_rel(v2, v1, nan_policy="omit")
        return ("d", dz, float(test.pvalue))

    try:
        test = stats.wilcoxon(v2, v1, zero_method="wilcox")
        nonzero = diff[diff != 0]
        ranks = stats.rankdata(abs(nonzero))
        positive_rank_sum = float(ranks[nonzero > 0].sum())
        negative_rank_sum = float(ranks[nonzero < 0].sum())
        denominator = positive_rank_sum + negative_rank_sum
        r_rb = (
            (positive_rank_sum - negative_rank_sum) / denominator
            if denominator != 0
            else np.nan
        )
        return ("r", float(r_rb), float(test.pvalue))
    except Exception:
        return ("d", dz, np.nan)


def _lookup_reliability_value(
    reliability_df: Optional[pd.DataFrame],
    feature_key: str,
    column: str,
) -> float:
    """Return a feature-level value from the reliability summary table."""
    if reliability_df is None or reliability_df.empty:
        return np.nan
    if "feature_key" not in reliability_df.columns or column not in reliability_df.columns:
        return np.nan
    rows = reliability_df[reliability_df["feature_key"].astype(str).eq(str(feature_key))]
    if rows.empty:
        return np.nan
    return float(pd.to_numeric(rows[column], errors="coerce").iloc[0])


def _source_table_label(source_table: str) -> str:
    labels = {
        "FT_UT_mean": "Mean Replicate",
        "FT_UT_best": "Best Replicate",
        "FT_UT_M_wave_mean": "Resting M-wave Mean",
        "QIF_total_torque_MVDC_normalised_summary": "QIF MVDC-Normalised Total Torque",
        "QIF_set_matched_MVDC_normalised_total_summary": "QIF Set-Matched MVDC-Normalised Total Torque",
        "QIF_residual_MVDC_torque_capacity_normalised_total_summary": (
            "QIF Residual-MVDC-Torque-Capacity-Normalised Total Torque"
        ),
        "QIF_remaining_MVDC_capacity_normalised_total_summary": (
            "QIF Residual-MVDC-Torque-Capacity-Normalised Total Torque"
        ),
        "QIF_set_torque_MVDC_normalised": "QIF Set-Level MVDC-Normalised Torque",
        "QIF_MVDC_change_metrics": "QIF MVDC Torque",
        "QIF_MVIC_change_metrics": "QIF MVIC Torque",
        "QIF_MVIC_complexity_pre_stim_change_metrics": "QIF MVIC Torque Complexity",
        "QIF_VA_change_metrics": "QIF % Voluntary Activation",
        "QIF_Qtp_torque_change_metrics": "QIF Potentiated Twitch (Qtp)",
        "QIF_db10_db100_torque_change_metrics": "QIF Doublet Twitches",
        "QIF_UT_torque_change_metrics": "QIF Unpotentiated Twitch (UT)",
        "QIF_M_wave_change_metrics": "QIF M-wave Fatigue",
        "QIF_M_wave_fatigue_summary": "QIF M-wave Fatigue Summary",
        "QIF_EMG_RMS_raw": "QIF EMG RMS",
        "QIF_EMG_RMS_normalised": "QIF Normalised EMG RMS",
        "QIF_EMG_AUC_drift": "QIF EMG AUC Drift",
        "QIF_EMG_PSD_set_values": "QIF EMG Power Spectrum",
        "QIF_EMG_PSD_drift": "QIF EMG Power Spectrum Drift",
        "QIF_EMG_RMS_drift": "QIF EMG RMS Drift",
        "QIF_EMG_RMS_levels": "QIF EMG RMS Levels",
        "QIF_EMG_RMS_normalised_drift": "QIF Normalised EMG RMS Drift",
        "QIF_EMG_RMS_normalised_levels": "QIF Normalised EMG RMS Levels",
        "QIF_EMG_AUC_levels": "QIF EMG AUC Levels",
        "QIF_EMG_PSD_levels": "QIF EMG Power Spectrum Levels",
        "QIF_NIRS_raw_SmO2_slopes": "QIF Sets NIRS SmO2 Raw",
        "QIF_NIRS_hampel_SmO2_slopes": "QIF Sets NIRS SmO2 Hampel",
        "QIF_NIRS_uniform_SmO2_slopes": "QIF Sets NIRS SmO2 Uniform",
        "QIF_NIRS_raw_THb_slopes": "QIF Sets NIRS THb Raw",
        "QIF_NIRS_hampel_THb_slopes": "QIF Sets NIRS THb Hampel",
        "QIF_NIRS_uniform_THb_slopes": "QIF Sets NIRS THb Uniform",
        "QIF_NIRS_kinetics_raw": "QIF MVIC NIRS Kinetics Raw",
        "QIF_NIRS_kinetics_hampel": "QIF MVIC NIRS Kinetics Hampel",
        "QIF_NIRS_kinetics_smoothed": "QIF MVIC NIRS Kinetics Smoothed",
    }
    return labels.get(str(source_table), str(source_table).replace("_", " "))


def _feature_context_label(df: pd.DataFrame, feature_key: str) -> str:
    if "source_table" in df.columns and df["source_table"].notna().any():
        source_table = df["source_table"].dropna().astype(str).iloc[0]
        return _source_table_label(source_table)
    if "__" in str(feature_key):
        source_table = str(feature_key).split("__", 1)[0]
        return _source_table_label(source_table)
    return ""


def _apply_basic_fatigue_filter(
    df: pd.DataFrame,
    *,
    basic_fatigue_only: bool,
) -> pd.DataFrame:
    """Keep only the core fatigue descriptors when requested."""
    if not basic_fatigue_only:
        return df
    if "metric" not in df.columns:
        raise KeyError("basic_fatigue_only=True requires a 'metric' column.")
    return df[df["metric"].astype(str).isin(BASIC_FATIGUE_METRICS)]


def _combined_keyword_text(df: pd.DataFrame) -> pd.Series:
    """Build one searchable label string per row from common reliability columns."""
    text = pd.Series("", index=df.index, dtype="object")
    for column in ["feature", "variable", "metric", "metric_label"]:
        if column in df.columns:
            text = text + " " + df[column].fillna("").astype(str)
    return text.str.strip()


def _apply_keyword_filters(
    df: pd.DataFrame,
    *,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Filter rows by case-insensitive keyword matches across feature metadata."""
    if not include_keywords and not exclude_keywords:
        return df

    label_text = _combined_keyword_text(df)
    out = df

    if include_keywords:
        pattern = "|".join(re.escape(str(term)) for term in include_keywords)
        out = out[label_text.str.contains(pattern, case=False, regex=True)]
        label_text = label_text.loc[out.index]

    if exclude_keywords:
        pattern = "|".join(re.escape(str(term)) for term in exclude_keywords)
        out = out[~label_text.str.contains(pattern, case=False, regex=True)]

    return out


EMG_REP_VARIABILITY_KEYWORDS = [
    "SD of Mean (between reps)",
    "CV of Mean (between reps)",
    "SD of Peak (between reps)",
    "CV of Peak (between reps)",
    "SD of Max0.2s (between reps)",
    "CV of Max0.2s (between reps)",
    "SD of AUC (between reps)",
    "CV of AUC (between reps)",
]


def _apply_emg_manuscript_focus(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the shared manuscript scope to EMG reliability figures."""
    if df.empty or "source_table" not in df.columns:
        return df

    out = df.copy()
    source = out["source_table"].fillna("").astype(str).str.upper()
    normalized_drift = source.eq("QIF_EMG_RMS_NORMALISED_DRIFT")
    if normalized_drift.any():
        label_text = _combined_keyword_text(out)
        mvdc_max = label_text.str.contains(
            r"MVDC\s*Max", case=False, regex=True, na=False
        )
        max_02s = label_text.str.contains(
            r"\(\s*Max\s*0\.?2s\s*\)", case=False, regex=True, na=False
        )
        out = out.loc[~normalized_drift | (mvdc_max & max_02s)].copy()

    return out


def _overview_filter_lines(
    filters: Sequence[str],
    *,
    width: int = 105,
) -> str:
    """Wrap overview audit text without allowing it to widen the canvas."""
    if not filters:
        return ""

    primary = [
        item for item in filters
        if not item.startswith(("include:", "exclude:"))
    ]
    keyword_audits = [
        item for item in filters
        if item.startswith(("include:", "exclude:"))
    ]
    lines = []
    if primary:
        lines.extend(textwrap.wrap(", ".join(primary), width=width))
    for audit in keyword_audits:
        lines.extend(textwrap.wrap(audit, width=width))
    return "\n".join(lines)


def _as_filter_values(values: Optional[object]) -> Optional[set[str]]:
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    return {str(value) for value in values}


def _format_overview_label(label: object) -> str:
    clean = str(label).replace("_", " ")
    clean = re.sub(r"\blt\s*(\d+)\b", r"< \1", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\bgt\s*(\d+)\b", r"> \1", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\b(\d+)\s*to\s*(\d+)\b", r"\1-\2", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\bcv\s*<\s*(\d+)\b", r"CV < \1", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\bcv\s*>\s*(\d+)\b", r"CV > \1", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\bcv\s*(\d+)-(\d+)\b", r"CV \1-\2", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\bicc\b", "ICC", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\bcv\b", "CV", clean, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", clean).strip()


def _apply_exact_filters(
    df: pd.DataFrame,
    *,
    candidate_tier: Optional[object] = None,
    domain: Optional[object] = None,
    component: Optional[object] = None,
) -> pd.DataFrame:
    """Filter manuscript-export reliability rows by exact metadata values."""
    out = df
    filters = {
        "candidate_tier": _as_filter_values(candidate_tier),
        "domain": _as_filter_values(domain),
        "component": _as_filter_values(component),
    }
    for column, values in filters.items():
        if values is None:
            continue
        if column not in out.columns:
            raise KeyError(f"{column!r} filter requires a '{column}' column.")
        out = out[out[column].astype(str).isin(values)]
    return out


def _mad_z(values: pd.Series) -> pd.Series:
    """Return modified MAD z-scores, with SD z-score fallback for zero MAD."""
    x = pd.to_numeric(values, errors="coerce")
    median = x.median()
    mad = (x - median).abs().median()
    if np.isfinite(mad) and mad > 0:
        return 0.6745 * (x - median) / mad

    sd = x.std(ddof=1)
    if np.isfinite(sd) and sd > 0:
        return (x - x.mean()) / sd

    return pd.Series(np.nan, index=x.index, dtype="float64")


def flag_feature_outliers(
    wide_df: pd.DataFrame,
    *,
    feature_key: str,
    dimensions: Sequence[str] = ("V1", "V2", "diff"),
    threshold: float = 3.5,
) -> pd.DataFrame:
    """Flag participant-level outliers for one feature using modified MAD z-scores."""
    df = wide_df[wide_df["feature_key"].astype(str).eq(str(feature_key))].copy()
    if df.empty:
        raise ValueError(f"No rows found for feature_key={feature_key!r}")

    df["V1"] = pd.to_numeric(df["V1"], errors="coerce")
    df["V2"] = pd.to_numeric(df["V2"], errors="coerce")
    df = df.dropna(subset=["V1", "V2"]).copy()
    if df.empty:
        raise ValueError(f"No paired V1/V2 data for feature_key={feature_key!r}")

    df["mean_v1_v2"] = df[["V1", "V2"]].mean(axis=1)
    df["diff_v2_minus_v1"] = df["V2"] - df["V1"]

    dimension_map = {
        "V1": "V1",
        "V2": "V2",
        "diff": "diff_v2_minus_v1",
        "difference": "diff_v2_minus_v1",
        "mean": "mean_v1_v2",
    }
    selected = [str(dim) for dim in dimensions]
    reasons = pd.Series("", index=df.index, dtype="object")

    for dim in selected:
        if dim not in dimension_map:
            raise ValueError(
                f"Unknown outlier dimension {dim!r}. Use V1, V2, diff, or mean."
            )
        source_col = dimension_map[dim]
        z_col = f"mad_z_{dim}"
        flag_col = f"outlier_{dim}"
        df[z_col] = _mad_z(df[source_col])
        df[flag_col] = df[z_col].abs() >= threshold
        reasons = reasons.mask(
            df[flag_col],
            reasons.where(reasons.eq(""), reasons + "; ") + f"{dim} MADz=" + df[z_col].round(2).astype(str),
        )

    outlier_cols = [f"outlier_{dim}" for dim in selected]
    df["is_outlier"] = df[outlier_cols].any(axis=1)
    df["outlier_reason"] = reasons.where(df["is_outlier"], "")

    keep_cols = [
        col
        for col in [
            "name_code",
            "sex",
            "feature",
            "feature_key",
            "source_table",
            "variable",
            "metric",
            "metric_label",
            "V1",
            "V2",
            "mean_v1_v2",
            "diff_v2_minus_v1",
            "is_outlier",
            "outlier_reason",
            "participant_id",
            "participant_id_label",
        ]
        if col in df.columns
    ]
    keep_cols.extend(
        [
            col
            for col in df.columns
            if (col.startswith("mad_z_") or col.startswith("outlier_"))
            and col not in keep_cols
        ]
    )
    return df[keep_cols].reset_index(drop=True)


def flag_reliability_outliers(
    wide_df: pd.DataFrame,
    *,
    feature_keys: Sequence[str],
    dimensions: Sequence[str] = ("V1", "V2", "diff"),
    threshold: float = 3.5,
    flagged_only: bool = True,
) -> pd.DataFrame:
    """Flag outliers across several reliability features and return one audit table."""
    tables: list[pd.DataFrame] = []
    for feature_key in feature_keys:
        flagged = flag_feature_outliers(
            wide_df,
            feature_key=str(feature_key),
            dimensions=dimensions,
            threshold=threshold,
        )
        if flagged_only:
            flagged = flagged[flagged["is_outlier"]].copy()
        if not flagged.empty:
            tables.append(flagged)

    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True, sort=False)


def _format_participant_id(value, *, prefix: str = "ID", width: int = 0) -> str:
    if pd.isna(value):
        return ""
    try:
        number = int(float(value))
        return f"{prefix}{number:0{width}d}"
    except Exception:
        return f"{prefix}{value}"


def attach_participant_ids(
    df: pd.DataFrame,
    participants: pd.DataFrame | Mapping[str, object],
    *,
    participant_col: str = "name_code",
    participants_code_col: str = "participant_code",
    participants_id_col: str = "ID",
    output_id_col: str = "participant_id",
    output_label_col: str = "participant_id_label",
    label_prefix: str = "ID",
    label_width: int = 0,
) -> pd.DataFrame:
    """Attach numeric participant IDs from QIF_participants.csv-style metadata."""
    if df.empty:
        return df.copy()
    if participant_col not in df.columns:
        raise KeyError(f"df is missing participant column: {participant_col}")

    out = df.copy()
    participants_df = pd.DataFrame(participants).copy()
    required = {participants_code_col, participants_id_col}
    missing = required.difference(participants_df.columns)
    if missing:
        raise KeyError(f"participants is missing required columns: {sorted(missing)}")

    lookup = (
        participants_df[[participants_code_col, participants_id_col]]
        .dropna(subset=[participants_code_col])
        .drop_duplicates(subset=[participants_code_col])
        .rename(
            columns={
                participants_code_col: participant_col,
                participants_id_col: output_id_col,
            }
        )
    )
    if output_id_col in out.columns:
        out = out.drop(columns=[output_id_col])
    if output_label_col in out.columns:
        out = out.drop(columns=[output_label_col])

    out = out.merge(lookup, on=participant_col, how="left")
    out[output_label_col] = out[output_id_col].map(
        lambda value: _format_participant_id(
            value,
            prefix=label_prefix,
            width=label_width,
        )
    )
    return out


def _outlier_display_label(
    row: pd.Series,
    *,
    row_index: int,
    deidentify_outliers: bool,
    outlier_label_col: str,
    participant_id_col: str,
    participant_id_label_col: str,
) -> str:
    if deidentify_outliers:
        label = row.get(participant_id_label_col, "")
        if pd.notna(label) and str(label):
            return str(label)
        participant_id = row.get(participant_id_col, np.nan)
        if pd.notna(participant_id):
            return _format_participant_id(participant_id)
        return f"Outlier {row_index + 1}"

    label = row.get(outlier_label_col, row.get("name_code", ""))
    return "" if pd.isna(label) else str(label)


def _feature_outliers_for_plot(
    df: pd.DataFrame,
    *,
    feature_key: str,
    dimensions: Sequence[str],
    threshold: float,
) -> pd.DataFrame:
    return flag_feature_outliers(
        df,
        feature_key=feature_key,
        dimensions=dimensions,
        threshold=threshold,
    ).loc[lambda out: out["is_outlier"]].copy()


def select_reliability_features(
    reliability_df: pd.DataFrame,
    *,
    source_table: Optional[str] = None,
    candidate_tier: Optional[object] = None,
    domain: Optional[object] = None,
    component: Optional[object] = None,
    contains: Optional[Sequence[str]] = None,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
    top_n: Optional[int] = None,
    sort_by: str = "icc_mixed_absolute_single",
    ascending: bool = False,
    basic_fatigue_only: bool = False,
) -> List[str]:
    """Return feature_keys for convenient plotting subsets."""
    df = reliability_df.copy()
    if source_table is not None and "source_table" in df.columns:
        df = df[df["source_table"].astype(str).eq(str(source_table))]
    df = _apply_exact_filters(
        df,
        candidate_tier=candidate_tier,
        domain=domain,
        component=component,
    )
    df = _apply_basic_fatigue_filter(df, basic_fatigue_only=basic_fatigue_only)
    df = _apply_keyword_filters(
        df,
        include_keywords=include_keywords,
        exclude_keywords=exclude_keywords,
    )
    if contains:
        pattern = "|".join(re.escape(term) for term in contains)
        label = df["feature"].fillna("").astype(str) + " " + df["feature_key"].fillna("").astype(str)
        df = df[label.str.contains(pattern, case=False, regex=True)]
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=ascending, na_position="last")
    if top_n is not None:
        df = df.head(top_n)
    return df["feature_key"].astype(str).tolist()


def plot_reliability_icc_cv_overview(
    reliability_df: pd.DataFrame,
    *,
    overview_label: Optional[str] = None,
    source_table: Optional[str] = None,
    candidate_tier: Optional[object] = None,
    domain: Optional[object] = None,
    component: Optional[object] = None,
    feature_class: Optional[str] = None,
    top_n: Optional[int] = None,
    save_dir: Optional[str | Path] = None,
    display_plot: bool = True,
    min_icc: Optional[float] = None,
    max_icc: Optional[float] = None,
    min_cv_pct: Optional[float] = None,
    max_cv_pct: Optional[float] = None,
    cv_tick_interval: float = 5,
    cv_axis_max: float = 100,
    basic_fatigue_only: bool = False,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
    annotate_values: bool = False,
    cv_line_alpha: float = 0.45,
    show_keyword_filters_in_title: bool = False,
    apply_manuscript_focus: bool = True,
) -> plt.Figure:
    """Plot ICC and CV% together for a quick reliability overview.

    When ``annotate_values`` is true, each ICC bar is labelled with its exact
    ICC and CV% estimate. ``cv_line_alpha`` controls the transparency of the
    CV trace so it can remain subordinate to those labels.
    """
    if not 0.0 <= cv_line_alpha <= 1.0:
        raise ValueError("cv_line_alpha must be between 0 and 1.")
    df = reliability_df.copy()
    if exclude_keywords is None and source_table is not None:
        source_text = str(source_table).upper()
        if source_text.startswith("QIF_EMG_"):
            exclude_keywords = EMG_REP_VARIABILITY_KEYWORDS
    if source_table is not None:
        df = df[df["source_table"].astype(str).eq(str(source_table))]
    if apply_manuscript_focus:
        df = _apply_emg_manuscript_focus(df)
    if feature_class is None and "feature_class" in df.columns:
        classes = [
            value for value in ("ordinal", "contrast")
            if df["feature_class"].astype(str).eq(value).any()
        ]
        if len(classes) > 1:
            figures = {}
            for value in classes:
                try:
                    figures[value] = plot_reliability_icc_cv_overview(
                        reliability_df,
                        overview_label=(
                            "aligned positions"
                            if value == "ordinal"
                            else "aligned trajectories"
                        ),
                        source_table=source_table,
                        candidate_tier=candidate_tier,
                        domain=domain,
                        component=component,
                        feature_class=value,
                        top_n=top_n,
                        save_dir=save_dir,
                        display_plot=display_plot,
                        min_icc=min_icc,
                        max_icc=max_icc,
                        min_cv_pct=min_cv_pct,
                        max_cv_pct=max_cv_pct,
                        cv_tick_interval=cv_tick_interval,
                        cv_axis_max=cv_axis_max,
                        basic_fatigue_only=basic_fatigue_only,
                        include_keywords=include_keywords,
                        exclude_keywords=exclude_keywords,
                        annotate_values=annotate_values,
                        cv_line_alpha=cv_line_alpha,
                        show_keyword_filters_in_title=show_keyword_filters_in_title,
                        apply_manuscript_focus=apply_manuscript_focus,
                    )
                except ValueError as error:
                    if "No reliability rows remain" not in str(error):
                        raise
            if figures:
                return figures
            raise ValueError(
                "No reliability rows remain after applying overview filters."
            )
    if feature_class is not None:
        if "feature_class" not in df.columns:
            raise KeyError("feature_class filtering requires a 'feature_class' column.")
        df = df[df["feature_class"].astype(str).eq(str(feature_class))]
    df = _apply_exact_filters(
        df,
        candidate_tier=candidate_tier,
        domain=domain,
        component=component,
    )
    df = _apply_basic_fatigue_filter(df, basic_fatigue_only=basic_fatigue_only)
    df = _apply_keyword_filters(
        df,
        include_keywords=include_keywords,
        exclude_keywords=exclude_keywords,
    )
    df = df.dropna(subset=["icc_mixed_absolute_single", "cv_pct"])
    if min_icc is not None:
        df = df[df["icc_mixed_absolute_single"] >= min_icc]
    if max_icc is not None:
        df = df[df["icc_mixed_absolute_single"] <= max_icc]
    if min_cv_pct is not None:
        df = df[df["cv_pct"] >= min_cv_pct]
    if max_cv_pct is not None:
        df = df[df["cv_pct"] <= max_cv_pct]
    if df.empty:
        raise ValueError("No reliability rows remain after applying overview filters.")
    df = df.sort_values("icc_mixed_absolute_single", ascending=True)
    if top_n is not None:
        df = df.tail(top_n)

    labels = []
    for _, row in df.iterrows():
        metric = row.get("metric", "")
        plot_label = row.get("plot_label", "")
        has_plot_label = not _is_blank_value(plot_label)
        raw_label = plot_label if has_plot_label else row["feature"]
        label_no_unit, unit = _plot_label_and_unit(
            str(raw_label),
            "" if has_plot_label else metric,
        )
        labels.append(_axis_label(label_no_unit, unit))
    y = np.arange(len(df))
    bar_colors = [reliability_color(value) for value in df["icc_mixed_absolute_single"]]

    icc_axis_max = 1.20 if annotate_values else 1.0
    fig, ax1 = plt.subplots(
        figsize=(14.0 if annotate_values else 13.0, max(4.8, 0.36 * len(df))),
        dpi=140,
    )
    ax1.axvspan(0.00, 0.50, color="#c95f5f", alpha=0.08, linewidth=0)
    ax1.axvspan(0.50, 0.75, color="#d7a84f", alpha=0.09, linewidth=0)
    ax1.axvspan(0.75, 0.90, color="#5f9f7a", alpha=0.09, linewidth=0)
    ax1.axvspan(0.90, icc_axis_max, color="#2f6f73", alpha=0.09, linewidth=0)
    ax1.barh(
        y,
        df["icc_mixed_absolute_single"],
        color=bar_colors,
        alpha=0.9,
        label="ICC(3,1) absolute agreement",
    )
    threshold_specs = [
        (0.50, "#b77b2f", "Moderate threshold"),
        (0.75, "#4e8a69", "Good threshold"),
        (0.90, "#23595c", "Excellent threshold"),
    ]
    for threshold, color, _ in threshold_specs:
        ax1.axvline(
            threshold,
            color=color,
            linestyle="--",
            linewidth=1.0,
            alpha=0.42,
            zorder=1,
        )
    ax1.set_xlim(0, icc_axis_max)
    if annotate_values:
        # Keep the interpretable ICC scale capped at 1.0 and reserve the
        # additional plotting region exclusively for exact-value labels.
        ax1.set_xticks(np.arange(0.0, 1.01, 0.2))
    ax1.set_xlabel("ICC(3,1) absolute agreement", color="#23595c")
    ax1.tick_params(axis="x", colors="#23595c")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8)
    for tick, color in zip(ax1.get_yticklabels(), bar_colors):
        tick.set_color(color)
        tick.set_fontweight("bold")
    title = "Reliability Overview"
    if source_table:
        title += f" - {_source_table_label(source_table)}"
    filters = []
    candidate_tier_values = _as_filter_values(candidate_tier)
    candidate_tier_label = (
        ", ".join(sorted(candidate_tier_values))
        if candidate_tier_values is not None
        else None
    )
    formatted_overview_label = ""
    if overview_label:
        formatted_overview_label = _format_overview_label(overview_label)
        if (
            candidate_tier_label is None
            or formatted_overview_label.lower() != candidate_tier_label.lower()
        ):
            filters.append(f"tier: {formatted_overview_label}")
    if candidate_tier_label is not None:
        filters.append(f"tier: {candidate_tier_label}")
    if domain is not None:
        filters.append("domain: " + ", ".join(sorted(_as_filter_values(domain))))
    if component is not None:
        filters.append("component: " + ", ".join(sorted(_as_filter_values(component))))
    if feature_class is not None:
        feature_class_label = (
            "aligned positions"
            if feature_class == "ordinal"
            else "aligned trajectories"
        )
        if feature_class_label.lower() not in formatted_overview_label.lower():
            filters.append(feature_class_label)
    if min_icc is not None:
        filters.append(f"ICC >= {min_icc:g}")
    if max_icc is not None:
        filters.append(f"ICC <= {max_icc:g}")
    if min_cv_pct is not None:
        filters.append(f"CV >= {min_cv_pct:g}%")
    if max_cv_pct is not None:
        filters.append(f"CV <= {max_cv_pct:g}%")
    if basic_fatigue_only:
        filters.append("basic fatigue descriptors")
    if show_keyword_filters_in_title:
        if include_keywords:
            filters.append(
                "include: " + ", ".join(str(term) for term in include_keywords)
            )
        if exclude_keywords:
            if list(exclude_keywords) == EMG_REP_VARIABILITY_KEYWORDS:
                filters.append("exclude: rep-to-rep SD and CV metrics")
            else:
                filters.append(
                    "exclude: " + ", ".join(str(term) for term in exclude_keywords)
                )
    if filters:
        title += "\n" + _overview_filter_lines(filters)
    ax1.set_title(title)
    ax1.grid(axis="x", alpha=0.18)

    ax2 = ax1.twiny()
    cv_plot = df["cv_pct"].clip(lower=0, upper=cv_axis_max)
    cv_over_cap = df["cv_pct"] > cv_axis_max
    ax2.plot(
        cv_plot,
        y,
        color="#7d4f98",
        marker="o",
        markersize=5.5,
        linewidth=1.5,
        alpha=cv_line_alpha,
        zorder=2,
        label="CV%",
    )
    if cv_over_cap.any():
        ax2.scatter(
            cv_plot[cv_over_cap],
            y[cv_over_cap],
            color="#7d4f98",
            marker=">",
            s=34,
            alpha=cv_line_alpha,
            zorder=4,
            label=f"CV% > {cv_axis_max:g}",
        )
    ax2.set_xlabel("CV%", color="#7d4f98")
    ax2.tick_params(axis="x", colors="#7d4f98")
    cv_upper = np.ceil(cv_axis_max / cv_tick_interval) * cv_tick_interval
    ax2.set_xlim(0, cv_upper)
    ax2.set_xticks(np.arange(0, cv_upper + cv_tick_interval, cv_tick_interval))

    if annotate_values:
        for y_position, icc_value, cv_value in zip(
            y,
            df["icc_mixed_absolute_single"],
            df["cv_pct"],
        ):
            ax1.annotate(
                f"ICC = {icc_value:.2f} | CV% = {cv_value:.1f}",
                xy=(icc_value, y_position),
                xytext=(5, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=7.5,
                color="#252525",
                clip_on=False,
                zorder=6,
            )

    legend_handles = [
        Patch(facecolor=color, edgecolor="none", label=f"{label} ICC ({low:.2f}-{min(high, 1.0):.2f})")
        for label, low, high, color in RELIABILITY_CLASSES
    ]
    legend_handles.extend(
        [
            Line2D([0], [0], color=color, linestyle="--", linewidth=1.2, label=label)
            for _, color, label in threshold_specs
        ]
    )
    legend_handles.append(
        Line2D(
            [0],
            [0],
            color="#7d4f98",
            marker="o",
            linewidth=1.5,
            label=f"CV% (capped at {cv_axis_max:g})",
        )
    )
    if cv_over_cap.any():
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color="#7d4f98",
                marker=">",
                linewidth=0,
                label=f"CV% > {cv_axis_max:g}",
            )
        )
    ax1.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=7.5,
        frameon=True,
        framealpha=0.92,
        borderpad=0.8,
    )

    fig.tight_layout()
    if save_dir is not None:
        out_dir = _ensure_dir(save_dir)
        suffix_parts = [
            overview_label or "",
            source_table or "all",
            "tier-" + "-".join(sorted(_as_filter_values(candidate_tier))) if candidate_tier is not None else "",
            "domain-" + "-".join(sorted(_as_filter_values(domain))) if domain is not None else "",
            "component-" + "-".join(sorted(_as_filter_values(component))) if component is not None else "",
            "class-" + str(feature_class) if feature_class is not None else "",
        ]
        suffix = "__".join(part for part in suffix_parts if part)
        _save_figure(fig, _safe_plot_path(out_dir, "reliability_icc_cv_overview", suffix))
    _display_or_close(fig, display_plot=display_plot)
    return fig


def plot_reliability_ranked_overview(
    reliability_df: pd.DataFrame,
    *,
    rank_by: str = "icc",
    overview_label: Optional[str] = None,
    source_table: Optional[str] = None,
    candidate_tier: Optional[object] = None,
    domain: Optional[object] = None,
    component: Optional[object] = None,
    top_n: Optional[int] = None,
    save_dir: Optional[str | Path] = None,
    display_plot: bool = True,
    min_icc: Optional[float] = None,
    max_icc: Optional[float] = None,
    min_cv_pct: Optional[float] = None,
    max_cv_pct: Optional[float] = None,
    basic_fatigue_only: bool = False,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
    color_by_cv: bool = False,
    cv_legend_outside: bool = True,
    annotate_cv: bool = False,
    show_value_labels: bool = True,
) -> plt.Figure:
    """Rank reliability measures using ICC or CV% as an independent criterion.

    ``rank_by="icc"`` ranks larger ICC(3,1) values as stronger rank
    consistency. ``rank_by="cv"`` ranks smaller CV% values as stronger
    relative repeatability. The non-selected statistic is intentionally absent
    from the plot so the two reliability concepts are not collapsed into a
    composite score.
    """
    criterion = str(rank_by).strip().lower()
    aliases = {
        "icc": "icc",
        "rank": "icc",
        "rank_consistency": "icc",
        "cv": "cv",
        "cv_pct": "cv",
        "variance": "cv",
    }
    if criterion not in aliases:
        raise ValueError("rank_by must be either 'icc' or 'cv'.")
    criterion = aliases[criterion]

    df = reliability_df.copy()
    if source_table is not None:
        if "source_table" not in df.columns:
            raise KeyError("reliability_df does not contain 'source_table'.")
        df = df[df["source_table"].astype(str).eq(str(source_table))]
    df = _apply_exact_filters(
        df,
        candidate_tier=candidate_tier,
        domain=domain,
        component=component,
    )
    df = _apply_basic_fatigue_filter(
        df, basic_fatigue_only=basic_fatigue_only
    )
    df = _apply_keyword_filters(
        df,
        include_keywords=include_keywords,
        exclude_keywords=exclude_keywords,
    )

    required_columns = {
        "feature", "icc_mixed_absolute_single", "cv_pct"
    }
    missing = sorted(required_columns.difference(df.columns))
    if missing:
        raise KeyError(f"reliability_df is missing required columns: {missing}")

    df["icc_mixed_absolute_single"] = pd.to_numeric(
        df["icc_mixed_absolute_single"], errors="coerce"
    )
    df["cv_pct"] = pd.to_numeric(df["cv_pct"], errors="coerce")
    if min_icc is not None:
        df = df[df["icc_mixed_absolute_single"] >= min_icc]
    if max_icc is not None:
        df = df[df["icc_mixed_absolute_single"] <= max_icc]
    if min_cv_pct is not None:
        df = df[df["cv_pct"] >= min_cv_pct]
    if max_cv_pct is not None:
        df = df[df["cv_pct"] <= max_cv_pct]

    value_column = "icc_mixed_absolute_single" if criterion == "icc" else "cv_pct"
    df = df.dropna(subset=[value_column]).copy()
    if criterion == "cv":
        df = df[df[value_column] >= 0]
    if df.empty:
        raise ValueError("No reliability rows remain after applying ranking filters.")

    # Select the strongest measures before reversing for a strongest-at-top barh plot.
    strongest_first = criterion == "icc"
    df = df.sort_values(value_column, ascending=not strongest_first, na_position="last")
    if top_n is not None:
        if top_n < 1:
            raise ValueError("top_n must be a positive integer.")
        df = df.head(top_n)
    df = df.iloc[::-1].reset_index(drop=True)

    labels = []
    for _, row in df.iterrows():
        metric = row.get("metric", "")
        label_no_unit, unit = _plot_label_and_unit(str(row["feature"]), metric)
        labels.append(_axis_label(label_no_unit, unit))

    y = np.arange(len(df))
    if criterion == "icc":
        colors = (
            [cv_stability_color(value) for value in df["cv_pct"]]
            if color_by_cv
            else [reliability_color(value) for value in df[value_column]]
        )
        xlabel = "ICC(3,1) absolute agreement"
        title = "Rank consistency (ICC)"
        value_labels = (
            [f"{icc:.2f} | CV {cv:.1f}%" for icc, cv in
             zip(df[value_column], df["cv_pct"])]
            if color_by_cv or annotate_cv
            else [f"{value:.2f}" for value in df[value_column]]
        )
    else:
        colors = [cv_stability_color(value) for value in df[value_column]]
        xlabel = "CV%"
        title = "Relative within-participant variability (CV%)"
        value_labels = [f"{value:.1f}%" for value in df[value_column]]

    fig, ax = plt.subplots(
        figsize=(12.0, max(4.8, 0.36 * len(df))), dpi=140
    )
    bars = ax.barh(y, df[value_column], color=colors, alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if criterion == "icc":
        for threshold, color in [(0.50, "#b77b2f"), (0.75, "#4e8a69"), (0.90, "#23595c")]:
            ax.axvline(
                threshold,
                color=color,
                linestyle="--",
                linewidth=0.9,
                alpha=0.35,
                zorder=0,
            )
        ax.set_xlim(min(0, float(df[value_column].min()), 0), 1.0)
    else:
        ax.set_xlim(0, max(float(df[value_column].max()) * 1.12, 1.0))

    show_cv_legend = criterion == "cv" or color_by_cv
    if criterion == "icc" and not color_by_cv:
        if cv_legend_outside:
            ax.legend(
                handles=_icc_classification_legend_handles(),
                loc="center left",
                bbox_to_anchor=(1.025, 0.5),
                borderaxespad=0.0,
                frameon=True,
                fontsize=8,
            )
        else:
            ax.legend(
                handles=_icc_classification_legend_handles(),
                loc="lower right",
                frameon=True,
                fontsize=8,
            )
    if show_cv_legend and cv_legend_outside:
        if criterion == "icc":
            cv_legend = ax.legend(
                handles=_cv_stability_legend_handles(),
                title="Bar colour: CV%",
                loc="upper left",
                bbox_to_anchor=(1.025, 0.78),
                borderaxespad=0.0,
                frameon=True,
                fontsize=8,
                title_fontsize=8.5,
            )
            ax.add_artist(cv_legend)
            ax.legend(
                handles=_icc_threshold_legend_handles(),
                title="Dashed lines: ICC",
                loc="lower left",
                bbox_to_anchor=(1.025, 0.22),
                borderaxespad=0.0,
                frameon=True,
                fontsize=8,
                title_fontsize=8.5,
            )
        else:
            ax.legend(
                handles=_cv_stability_legend_handles(),
                title="Relative variability",
                loc="center left",
                bbox_to_anchor=(1.025, 0.5),
                borderaxespad=0.0,
                frameon=True,
                fontsize=8,
                title_fontsize=8.5,
            )
    elif show_cv_legend:
        ax.legend(
            handles=_cv_stability_legend_handles(),
            title="Bar colour: CV%" if criterion == "icc" else "Relative variability",
            loc="lower right",
            frameon=True,
            fontsize=8,
            title_fontsize=8.5,
        )

    if show_value_labels:
        x_range = ax.get_xlim()[1] - ax.get_xlim()[0]
        for bar, label in zip(bars, value_labels):
            ax.text(
                bar.get_width() + 0.008 * x_range,
                bar.get_y() + bar.get_height() / 2,
                label,
                va="center",
                fontsize=8,
            )

    if source_table:
        title += f" - {_source_table_label(source_table)}"
    context = []
    if overview_label:
        context.append(_format_overview_label(overview_label))
    if candidate_tier is not None:
        context.append("tier: " + ", ".join(sorted(_as_filter_values(candidate_tier))))
    if domain is not None:
        context.append("domain: " + ", ".join(sorted(_as_filter_values(domain))))
    if component is not None:
        context.append("component: " + ", ".join(sorted(_as_filter_values(component))))
    if context:
        title += "\n" + ", ".join(context)
    ax.set_title(title)
    show_outside_legend = cv_legend_outside and (
        show_cv_legend or criterion == "icc"
    )
    fig.tight_layout(
        rect=(0, 0, 0.82, 1)
        if show_outside_legend
        else None
    )

    if save_dir is not None:
        out_dir = _ensure_dir(save_dir)
        suffix_parts = [
            criterion,
            overview_label or "",
            source_table or "all",
            "tier-" + "-".join(sorted(_as_filter_values(candidate_tier)))
            if candidate_tier is not None else "",
            "domain-" + "-".join(sorted(_as_filter_values(domain)))
            if domain is not None else "",
            "component-" + "-".join(sorted(_as_filter_values(component)))
            if component is not None else "",
        ]
        suffix = "__".join(part for part in suffix_parts if part)
        _save_figure(
            fig,
            _safe_plot_path(out_dir, "reliability_ranked_overview", suffix),
        )
    _display_or_close(fig, display_plot=display_plot)
    return fig


def plot_aligned_contrast_reliability_overviews(
    reliability_df: pd.DataFrame,
    *,
    family_label: str,
    output_path: str | Path,
    source_table: Optional[str] = None,
    min_icc: Optional[float] = 0.5,
    max_cv_pct: Optional[float] = 100,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
    display_plot: bool = True,
    annotate_values: bool = False,
    cv_line_alpha: float = 0.45,
) -> dict:
    """Export tiered and focused ICC/CV screens for aligned contrasts."""
    required = {"feature_class", "icc_mixed_absolute_single", "cv_pct"}
    missing = sorted(required.difference(reliability_df.columns))
    if missing:
        raise KeyError(f"Aligned-contrast overview is missing columns: {missing}")

    focused = reliability_df.loc[
        reliability_df["feature_class"].astype(str).eq("contrast")
    ].copy()
    if source_table is not None:
        focused = focused.loc[
            focused["source_table"].astype(str).eq(str(source_table))
        ]
    focused = _apply_emg_manuscript_focus(focused)
    if exclude_keywords is None and "source_table" in focused.columns:
        source_names = focused["source_table"].fillna("").astype(str).str.upper()
        if source_names.str.startswith("QIF_EMG_").any():
            exclude_keywords = EMG_REP_VARIABILITY_KEYWORDS
    focused = _apply_keyword_filters(
        focused,
        include_keywords=include_keywords,
        exclude_keywords=exclude_keywords,
    )
    if {"variable", "contrast"}.issubset(focused.columns):
        focused["feature"] = (
            focused["variable"].fillna("Measure").astype(str)
            + " | "
            + focused["contrast"].fillna("Aligned contrast").astype(str)
        )
    if "metric" in focused.columns:
        absolute_change = focused["metric"].astype(str).str.contains(
            "Absolute Change", case=False, regex=False, na=False
        )
        focused.loc[absolute_change, "metric"] = "Absolute Change"
        if "metric_label" in focused.columns:
            focused.loc[absolute_change, "metric_label"] = "Absolute Change"
    if focused.empty:
        raise ValueError(f"No aligned contrasts available for {family_label}.")

    output_dir = _ensure_dir(Path(output_path) / "aligned_contrasts")
    tiered = None
    try:
        tiered = plot_reliability_icc_cv_overview(
            focused,
            overview_label=f"{family_label}: aligned contrasts",
            feature_class="contrast",
            min_icc=min_icc,
            max_cv_pct=max_cv_pct,
            cv_axis_max=100,
            save_dir=output_dir / "tiered_overview",
            display_plot=display_plot,
            annotate_values=annotate_values,
            cv_line_alpha=cv_line_alpha,
        )
    except ValueError as error:
        if "No reliability rows remain" not in str(error):
            raise
        print(
            f"{family_label}: no aligned contrasts met the tiered "
            f"ICC/CV thresholds; complete ranked screens were retained."
        )
    icc = plot_reliability_ranked_overview(
        focused,
        rank_by="icc",
        top_n=None,
        overview_label=f"{family_label}: aligned contrasts",
        save_dir=output_dir / "focused_rankings",
        display_plot=display_plot,
    )
    cv = plot_reliability_ranked_overview(
        focused,
        rank_by="cv",
        top_n=None,
        overview_label=f"{family_label}: aligned contrasts",
        save_dir=output_dir / "focused_rankings",
        display_plot=display_plot,
    )
    return {
        "data": focused,
        "tiered": tiered,
        "icc": icc,
        "cv": cv,
        "output_path": output_dir,
    }


def plot_nirs_smo2_ranked_overviews(
    reliability_df: pd.DataFrame,
    *,
    signal_label: str,
    output_path: str | Path,
    display_plot: bool = True,
) -> dict:
    """Generate complete and focused ICC/CV plots for one SmO2 signal stream.

    ICC panels use ICC-class colours, the standard ICC threshold legend, and
    ICC-only value labels. CV panels use the shared CV stability palette and
    omit redundant bar-end values.
    """
    if "feature" not in reliability_df.columns:
        raise KeyError("reliability_df does not contain 'feature'.")

    feature_text = reliability_df["feature"].astype(str)
    qif_set_pattern = (
        r"^Set\s+\d+\s+SmO2\s+"
        r"(?:Mean|SD|CV|Linear Trend)$"
    )
    smo2_df = reliability_df.loc[
        feature_text.str.match(qif_set_pattern, case=False, na=False)
    ].copy()

    if "source_table" in smo2_df.columns:
        source_text = smo2_df["source_table"].astype(str)
        smo2_df = smo2_df.loc[
            source_text.str.contains("SmO2", case=False, na=False)
            & source_text.str.contains("slope", case=False, na=False)
        ].copy()

    if smo2_df.empty:
        raise ValueError(
            "No QIF set SmO2 Mean/SD/CV/Linear Trend rows were found. "
            "Pass the dedicated raw, Hampel, or uniform SmO2 reliability "
            "table rather than the reused nirs_component_reliability object."
        )

    mean_df = smo2_df.loc[
        smo2_df["feature"].astype(str).str.endswith(
            "SmO2 Mean", na=False
        )
    ].copy()
    linear_trend_df = smo2_df.loc[
        smo2_df["feature"].astype(str).str.endswith(
            "SmO2 Linear Trend", na=False
        )
    ].copy()

    plot_path = (
        Path(output_path)
        / "plots"
        / "ranked_overviews"
    )
    plot_path.mkdir(parents=True, exist_ok=True)

    common = {
        "top_n": None,
        "cv_legend_outside": True,
        "save_dir": plot_path,
        "display_plot": display_plot,
    }

    figures = {
        "all_icc": plot_reliability_ranked_overview(
            smo2_df,
            rank_by="icc",
            overview_label=f"{signal_label}: all metrics",
            color_by_cv=False,
            annotate_cv=False,
            show_value_labels=True,
            **common,
        ),
        "all_cv": plot_reliability_ranked_overview(
            smo2_df,
            rank_by="cv",
            overview_label=f"{signal_label}: all metrics",
            show_value_labels=True,
            **common,
        ),
        "mean_cv": plot_reliability_ranked_overview(
            mean_df,
            rank_by="cv",
            overview_label=f"{signal_label}: set mean",
            show_value_labels=True,
            **common,
        ),
        "linear_trend_cv": plot_reliability_ranked_overview(
            linear_trend_df,
            rank_by="cv",
            overview_label=f"{signal_label}: linear trend",
            show_value_labels=True,
            **common,
        ),
    }

    print(f"Saved {signal_label} ranked plots to: {plot_path}")
    return {
        "figures": figures,
        "plot_path": plot_path,
    }


def build_focused_m_wave_reliability(
    reliability_df: pd.DataFrame,
    configuration: str,
) -> pd.DataFrame:
    """Select and clean position-specific M-wave amplitude and AUC levels."""
    if "feature" not in reliability_df.columns:
        raise KeyError("reliability_df does not contain 'feature'.")

    configuration = str(configuration).strip().title()
    if configuration not in {"Proximal", "Bipolar"}:
        raise ValueError("configuration must be 'Proximal' or 'Bipolar'.")

    feature_text = reliability_df["feature"].astype(str)
    focused = reliability_df.loc[
        feature_text.str.startswith(f"{configuration}_")
        & feature_text.str.contains(
            r"(?:Amplitude_First|AUC_First|Amplitude_Full|AUC_Full)",
            regex=True,
            na=False,
        )
        & feature_text.str.contains(
            r"(?:Baseline|Second Last|Last)$",
            regex=True,
            na=False,
        )
        & ~feature_text.str.contains(
            "Common", case=False, regex=False, na=False
        )
    ].copy()

    if focused.empty:
        raise ValueError(
            f"No focused {configuration} M-wave amplitude/AUC rows were found."
        )

    original_feature = focused["feature"].astype(str)
    focused["m_wave_measure"] = np.select(
        [
            original_feature.str.contains("Amplitude_First", regex=False),
            original_feature.str.contains("AUC_First", regex=False),
            original_feature.str.contains("Amplitude_Full", regex=False),
            original_feature.str.contains("AUC_Full", regex=False),
        ],
        [
            "First Phase amplitude",
            "First Phase AUC",
            "Full Wave amplitude",
            "Full Wave AUC",
        ],
        default="M-wave measure",
    )
    focused["qif_position"] = np.select(
        [
            original_feature.str.endswith("Baseline"),
            original_feature.str.endswith("Second Last"),
            original_feature.str.endswith("Last"),
        ],
        ["Baseline", "Second Last QIF Set", "Last QIF Set"],
        default="",
    )
    focused["unit"] = np.where(
        focused["m_wave_measure"].str.contains("AUC", regex=False),
        "mV.ms",
        "mV",
    )
    focused["feature"] = (
        focused["m_wave_measure"]
        + " | "
        + focused["qif_position"]
        + " ("
        + focused["unit"]
        + ")"
    )
    focused["metric"] = ""
    return focused


def plot_feature_v1_v2(
    wide_df: pd.DataFrame,
    *,
    feature_key: str,
    reliability_df: Optional[pd.DataFrame] = None,
    save_dir: Optional[str | Path] = None,
    display_plot: bool = True,
    legend_outside: bool = False,
    stats_outside: bool = False,
    label_outliers: bool = False,
    outlier_dimensions: Sequence[str] = ("V1", "V2", "diff"),
    outlier_threshold: float = 3.5,
    outlier_label_col: str = "name_code",
    deidentify_outliers: bool = True,
    participant_id_col: str = "participant_id",
    participant_id_label_col: str = "participant_id_label",
    excluded_outliers_df: Optional[pd.DataFrame] = None,
) -> plt.Figure:
    """Plot V1 vs V2 paired values for one feature."""
    df = wide_df[wide_df["feature_key"].astype(str).eq(str(feature_key))].copy()
    df["V1"] = pd.to_numeric(df["V1"], errors="coerce")
    df["V2"] = pd.to_numeric(df["V2"], errors="coerce")
    df = df.dropna(subset=["V1", "V2"])
    if df.empty:
        raise ValueError(f"No paired V1/V2 data for feature_key={feature_key!r}")

    raw_label = df["feature"].dropna().iloc[0] if "feature" in df and df["feature"].notna().any() else feature_key
    metric = df["metric"].dropna().iloc[0] if "metric" in df and df["metric"].notna().any() else ""
    label_no_unit, unit = _plot_label_and_unit(raw_label, metric)
    unit_suffix = _unit_suffix(unit)
    context_label = _feature_context_label(df, feature_key)
    diff = df["V2"] - df["V1"]
    y_low, y_high = _padded_limits(
        pd.concat([df["V1"], df["V2"]]),
        pad_fraction=0.12,
        top_extra_fraction=0.22,
    )
    cv_pct = (
        float((diff.std(ddof=1) / np.sqrt(2)) / df[["V1", "V2"]].to_numpy().mean() * 100)
        if df[["V1", "V2"]].to_numpy().mean() != 0
        else np.nan
    )
    effect_label, effect_value, p_value = _paired_effect_and_p(df["V1"], df["V2"])
    mdc95 = _lookup_reliability_value(reliability_df, feature_key, "mdc95")
    mdc_text = (
        f"MDC95 = {mdc95:.2f}{unit_suffix}\n"
        if np.isfinite(mdc95)
        else ""
    )

    fig_width = 8.4 if (legend_outside or stats_outside) else 6.6
    fig, ax = plt.subplots(figsize=(fig_width, 5.8), dpi=150)
    for _, row in df.iterrows():
        color = _sex_color(row.get("sex"))
        ax.plot([1, 2], [row["V1"], row["V2"]], color=color, alpha=0.38, linewidth=1.1)
        ax.scatter(
            [1, 2],
            [row["V1"], row["V2"]],
            color=color,
            s=30,
            alpha=0.9,
            edgecolor="white",
            linewidth=0.45,
            zorder=3,
        )

    excluded = pd.DataFrame()
    if excluded_outliers_df is not None and not excluded_outliers_df.empty:
        excluded = excluded_outliers_df[
            excluded_outliers_df["feature_key"].astype(str).eq(str(feature_key))
        ].copy()
        if not excluded.empty:
            excluded["V1"] = pd.to_numeric(excluded["V1"], errors="coerce")
            excluded["V2"] = pd.to_numeric(excluded["V2"], errors="coerce")
            excluded = excluded.dropna(subset=["V1", "V2"])
            for i, (_, row) in enumerate(excluded.iterrows()):
                ax.plot(
                    [1, 2],
                    [row["V1"], row["V2"]],
                    color="#cc6b26",
                    alpha=0.55,
                    linewidth=1.0,
                    linestyle="--",
                    zorder=2,
                )
                ax.scatter(
                    [1, 2],
                    [row["V1"], row["V2"]],
                    marker="x",
                    color="#cc6b26",
                    s=46,
                    linewidth=1.25,
                    zorder=6,
                )
                label = _outlier_display_label(
                    row,
                    row_index=i,
                    deidentify_outliers=deidentify_outliers,
                    outlier_label_col=outlier_label_col,
                    participant_id_col=participant_id_col,
                    participant_id_label_col=participant_id_label_col,
                )
                if label:
                    ax.annotate(
                        label,
                        xy=(2, row["V2"]),
                        xytext=(8, 7),
                        textcoords="offset points",
                        fontsize=7.3,
                        color="#a34e16",
                        ha="left",
                        va="bottom",
                        arrowprops=dict(arrowstyle="-", color="#cc6b26", lw=0.7, alpha=0.8),
                    )

    means = [df["V1"].mean(), df["V2"].mean()]
    sds = [df["V1"].std(ddof=1), df["V2"].std(ddof=1)]
    ax.errorbar(
        [1, 2],
        means,
        yerr=sds,
        color="black",
        linewidth=2.2,
        marker="o",
        markersize=6,
        capsize=5,
        label="Mean ± SD",
        zorder=4,
    )
    y_limit_values = [df["V1"], df["V2"]]
    if not excluded.empty:
        y_limit_values.extend([excluded["V1"], excluded["V2"]])
    y_low, y_high = _padded_limits(
        pd.concat(y_limit_values),
        pad_fraction=0.12,
        top_extra_fraction=0.22,
    )
    ax.set_xlim(0.75, 2.25)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["V1", "V2"])
    ax.set_ylim(y_low, y_high)
    ax.set_ylabel(_axis_label(label_no_unit, unit))
    title = str(label_no_unit)
    if context_label:
        title += f"\n{context_label}"
    ax.set_title(title, pad=14)
    ax.grid(axis="y", alpha=0.25)

    if label_outliers:
        outliers = _feature_outliers_for_plot(
            df,
            feature_key=feature_key,
            dimensions=outlier_dimensions,
            threshold=outlier_threshold,
        )
        if not outliers.empty:
            ax.scatter(
                [2] * len(outliers),
                outliers["V2"],
                s=72,
                facecolors="none",
                edgecolors="#cc6b26",
                linewidths=1.3,
                zorder=5,
            )
            for i, (_, row) in enumerate(outliers.iterrows()):
                label = _outlier_display_label(
                    row,
                    row_index=i,
                    deidentify_outliers=deidentify_outliers,
                    outlier_label_col=outlier_label_col,
                    participant_id_col=participant_id_col,
                    participant_id_label_col=participant_id_label_col,
                )
                if not label:
                    continue
                ax.annotate(
                    label,
                    xy=(2, row["V2"]),
                    xytext=(8, 7 + (i % 3) * 8),
                    textcoords="offset points",
                    fontsize=7.3,
                    color="#a34e16",
                    ha="left",
                    va="bottom",
                    arrowprops=dict(arrowstyle="-", color="#cc6b26", lw=0.7, alpha=0.8),
                )

    annotation = f"n = {len(df)}\n"
    if not excluded.empty:
        annotation += f"outliers removed = {len(excluded)}\n"
    if context_label:
        annotation += f"{context_label}\n"
    annotation += (
        f"V1 = {means[0]:.2f} ± {sds[0]:.2f}{unit_suffix}\n"
        f"V2 = {means[1]:.2f} ± {sds[1]:.2f}{unit_suffix}\n"
        f"mean Δ = {diff.mean():+.2f}{unit_suffix}\n"
        f"CV = {cv_pct:.1f}%\n"
        f"{mdc_text}"
        f"{effect_label} = {effect_value:.2f} ({_effect_interpretation(effect_label, effect_value)})\n"
        f"p = {_format_p(p_value)}"
    )
    text_kwargs = dict(
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.80", alpha=0.92),
    )
    if stats_outside:
        y_pos = 0.66 if legend_outside else 1.0
        ax.text(1.02, y_pos, annotation, ha="left", **text_kwargs)
    else:
        ax.text(0.03, 0.96, annotation, ha="left", **text_kwargs)

    handles = _sex_legend_handles(df)
    handles.append(Line2D([0], [0], color="black", marker="o", linewidth=2.2, label="Mean ± SD"))
    if label_outliers:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor="none",
                markeredgecolor="#cc6b26",
                markeredgewidth=1.3,
                markersize=7,
                label=f"MAD outlier (|z|≥{outlier_threshold:g})",
            )
        )
    if not excluded.empty:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="x",
                linestyle="--",
                color="#cc6b26",
                markeredgewidth=1.25,
                markersize=7,
                label="Removed outlier",
            )
        )
    legend_kwargs = dict(
        handles=handles,
        frameon=True,
        framealpha=0.92,
        edgecolor="0.85",
        fontsize=8,
    )
    if legend_outside:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), **legend_kwargs)
    else:
        ax.legend(loc="upper right", **legend_kwargs)
    fig.tight_layout()

    if save_dir is not None:
        out_dir = _ensure_dir(save_dir)
        _save_figure(fig, _safe_plot_path(out_dir, "paired_v1_v2", feature_key))
    _display_or_close(fig, display_plot=display_plot)
    return fig


def plot_bland_altman(
    wide_df: pd.DataFrame,
    *,
    feature_key: str,
    reliability_df: Optional[pd.DataFrame] = None,
    save_dir: Optional[str | Path] = None,
    display_plot: bool = True,
    legend_outside: bool = False,
    stats_outside: bool = False,
    label_outliers: bool = False,
    outlier_dimensions: Sequence[str] = ("V1", "V2", "diff"),
    outlier_threshold: float = 3.5,
    outlier_label_col: str = "name_code",
    deidentify_outliers: bool = True,
    participant_id_col: str = "participant_id",
    participant_id_label_col: str = "participant_id_label",
    excluded_outliers_df: Optional[pd.DataFrame] = None,
) -> plt.Figure:
    """Plot Bland-Altman mean vs V2-V1 difference for one feature."""
    df = wide_df[wide_df["feature_key"].astype(str).eq(str(feature_key))].copy()
    df["V1"] = pd.to_numeric(df["V1"], errors="coerce")
    df["V2"] = pd.to_numeric(df["V2"], errors="coerce")
    df = df.dropna(subset=["V1", "V2"])
    if df.empty:
        raise ValueError(f"No paired V1/V2 data for feature_key={feature_key!r}")

    raw_label = df["feature"].dropna().iloc[0] if "feature" in df and df["feature"].notna().any() else feature_key
    metric = df["metric"].dropna().iloc[0] if "metric" in df and df["metric"].notna().any() else ""
    label_no_unit, unit = _plot_label_and_unit(raw_label, metric)
    unit_suffix = _unit_suffix(unit)
    context_label = _feature_context_label(df, feature_key)
    mean_values = df[["V1", "V2"]].mean(axis=1)
    diff = df["V2"] - df["V1"]
    bias = diff.mean()
    sd_diff = diff.std(ddof=1)
    loa_low = bias - 1.96 * sd_diff
    loa_high = bias + 1.96 * sd_diff
    mdc95 = _lookup_reliability_value(reliability_df, feature_key, "mdc95")

    fig_width = 8.4 if (legend_outside or stats_outside) else 6.6
    fig, ax = plt.subplots(figsize=(fig_width, 5.4), dpi=150)
    colors = df["sex"].map(SEX_COLORS).fillna("#555555")
    ax.scatter(mean_values, diff, c=colors, s=42, alpha=0.88, edgecolor="white", linewidth=0.45)
    excluded = pd.DataFrame()
    if excluded_outliers_df is not None and not excluded_outliers_df.empty:
        excluded = excluded_outliers_df[
            excluded_outliers_df["feature_key"].astype(str).eq(str(feature_key))
        ].copy()
        if not excluded.empty:
            excluded["V1"] = pd.to_numeric(excluded["V1"], errors="coerce")
            excluded["V2"] = pd.to_numeric(excluded["V2"], errors="coerce")
            excluded = excluded.dropna(subset=["V1", "V2"])
            excluded_mean = excluded[["V1", "V2"]].mean(axis=1)
            excluded_diff = excluded["V2"] - excluded["V1"]
            ax.scatter(
                excluded_mean,
                excluded_diff,
                marker="x",
                color="#cc6b26",
                s=60,
                linewidths=1.35,
                zorder=6,
            )
            for i, (_, row) in enumerate(excluded.iterrows()):
                label = _outlier_display_label(
                    row,
                    row_index=i,
                    deidentify_outliers=deidentify_outliers,
                    outlier_label_col=outlier_label_col,
                    participant_id_col=participant_id_col,
                    participant_id_label_col=participant_id_label_col,
                )
                if not label:
                    continue
                x = (row["V1"] + row["V2"]) / 2
                y = row["V2"] - row["V1"]
                ax.annotate(
                    label,
                    xy=(x, y),
                    xytext=(8, 7),
                    textcoords="offset points",
                    fontsize=7.3,
                    color="#a34e16",
                    ha="left",
                    va="bottom",
                    arrowprops=dict(arrowstyle="-", color="#cc6b26", lw=0.7, alpha=0.8),
                )
    ax.axhline(bias, color="black", linewidth=1.45)
    ax.axhline(loa_low, color="#8c3f2d", linestyle="--", linewidth=1.25)
    ax.axhline(loa_high, color="#8c3f2d", linestyle="--", linewidth=1.2)
    if np.isfinite(mdc95):
        ax.axhline(mdc95, color="#6c5b9a", linestyle=":", linewidth=1.25)
        ax.axhline(-mdc95, color="#6c5b9a", linestyle=":", linewidth=1.25)
    ax.axhline(0, color="0.65", linewidth=1.0)
    ax.set_xlabel(f"Mean of V1 and V2 ({unit})" if unit else "Mean of V1 and V2")
    ax.set_ylabel(f"V2 - V1 ({unit})" if unit else "V2 - V1")
    title = str(label_no_unit)
    if context_label:
        title += f"\n{context_label}"
    ax.set_title(title, pad=14)
    ax.grid(alpha=0.22)

    if label_outliers:
        outliers = _feature_outliers_for_plot(
            df,
            feature_key=feature_key,
            dimensions=outlier_dimensions,
            threshold=outlier_threshold,
        )
        if not outliers.empty:
            outlier_mean = outliers[["V1", "V2"]].mean(axis=1)
            outlier_diff = outliers["V2"] - outliers["V1"]
            ax.scatter(
                outlier_mean,
                outlier_diff,
                s=82,
                facecolors="none",
                edgecolors="#cc6b26",
                linewidths=1.3,
                zorder=5,
            )
            for i, (_, row) in enumerate(outliers.iterrows()):
                label = _outlier_display_label(
                    row,
                    row_index=i,
                    deidentify_outliers=deidentify_outliers,
                    outlier_label_col=outlier_label_col,
                    participant_id_col=participant_id_col,
                    participant_id_label_col=participant_id_label_col,
                )
                if not label:
                    continue
                x = (row["V1"] + row["V2"]) / 2
                y = row["V2"] - row["V1"]
                ax.annotate(
                    label,
                    xy=(x, y),
                    xytext=(8, 7 + (i % 3) * 8),
                    textcoords="offset points",
                    fontsize=7.3,
                    color="#a34e16",
                    ha="left",
                    va="bottom",
                    arrowprops=dict(arrowstyle="-", color="#cc6b26", lw=0.7, alpha=0.8),
                )

    y_low, y_high = _padded_limits(
        pd.concat(
            [
                diff,
                excluded["V2"] - excluded["V1"] if not excluded.empty else pd.Series(dtype=float),
                pd.Series([loa_low, loa_high, bias, 0, mdc95, -mdc95]),
            ]
        ),
        pad_fraction=0.14,
        top_extra_fraction=0.22,
    )
    ax.set_ylim(y_low, y_high)
    mdc_text = (
        f"MDC95 = {mdc95:.2f}{unit_suffix}\n"
        if np.isfinite(mdc95)
        else ""
    )

    annotation = f"n = {len(df)}\n"
    if not excluded.empty:
        annotation += f"outliers removed = {len(excluded)}\n"
    if context_label:
        annotation += f"{context_label}\n"
    annotation += (
        f"Bias = {bias:+.2f}{unit_suffix}\n"
        f"95% U LoA = {loa_high:+.2f}{unit_suffix}\n"
        f"95% L LoA = {loa_low:+.2f}{unit_suffix}\n"
        f"{mdc_text}".rstrip()
    )
    text_kwargs = dict(
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.80", alpha=0.92),
    )
    if stats_outside:
        y_pos = 0.62 if legend_outside else 1.0
        ax.text(1.02, y_pos, annotation, ha="left", **text_kwargs)
    else:
        ax.text(0.03, 0.96, annotation, ha="left", **text_kwargs)

    handles = _sex_legend_handles(df)
    handles.extend(
        [
            Line2D([0], [0], color="black", linewidth=1.45, label="Bias"),
            Line2D([0], [0], color="#8c3f2d", linestyle="--", linewidth=1.25, label="95% LoA"),
        ]
    )
    if np.isfinite(mdc95):
        handles.append(
            Line2D([0], [0], color="#6c5b9a", linestyle=":", linewidth=1.25, label="±MDC95")
        )
    if label_outliers:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor="none",
                markeredgecolor="#cc6b26",
                markeredgewidth=1.3,
                markersize=7,
                label=f"MAD outlier (|z|≥{outlier_threshold:g})",
            )
        )
    if not excluded.empty:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="x",
                linestyle="none",
                color="#cc6b26",
                markeredgewidth=1.35,
                markersize=7,
                label="Removed outlier",
            )
        )
    legend_kwargs = dict(
        handles=handles,
        frameon=True,
        framealpha=0.92,
        edgecolor="0.85",
        fontsize=8,
    )
    if legend_outside:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), **legend_kwargs)
    else:
        ax.legend(loc="upper right", **legend_kwargs)
    fig.tight_layout()

    if save_dir is not None:
        out_dir = _ensure_dir(save_dir)
        _save_figure(fig, _safe_plot_path(out_dir, "bland_altman", feature_key))
    _display_or_close(fig, display_plot=display_plot)
    return fig


def plot_selected_feature_panels(
    wide_df: pd.DataFrame,
    *,
    feature_keys: Sequence[str],
    reliability_df: Optional[pd.DataFrame] = None,
    save_dir: Optional[str | Path] = None,
    display_plot: bool = True,
    min_icc: Optional[float] = None,
    max_icc: Optional[float] = None,
    min_cv_pct: Optional[float] = None,
    max_cv_pct: Optional[float] = None,
    basic_fatigue_only: bool = False,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
    legend_outside: bool = True,
    stats_outside: bool = True,
    label_outliers: bool = False,
    outlier_dimensions: Sequence[str] = ("V1", "V2", "diff"),
    outlier_threshold: float = 3.5,
    outlier_label_col: str = "name_code",
    deidentify_outliers: bool = True,
    participant_id_col: str = "participant_id",
    participant_id_label_col: str = "participant_id_label",
    excluded_outliers_df: Optional[pd.DataFrame] = None,
) -> None:
    """Create paired and Bland-Altman plots for several selected features."""
    feature_keys = list(feature_keys)
    needs_filtering = (
        any(value is not None for value in [min_icc, max_icc, min_cv_pct, max_cv_pct])
        or basic_fatigue_only
        or include_keywords
        or exclude_keywords
    )
    if needs_filtering:
        if reliability_df is None:
            raise ValueError("reliability_df is required when filtering selected feature panels.")
        filter_df = reliability_df.copy()
        if "feature_key" not in filter_df.columns:
            raise KeyError("reliability_df must contain 'feature_key' for panel filtering.")
        filter_df = filter_df[filter_df["feature_key"].astype(str).isin([str(key) for key in feature_keys])]
        filter_df = _apply_basic_fatigue_filter(filter_df, basic_fatigue_only=basic_fatigue_only)
        filter_df = _apply_keyword_filters(
            filter_df,
            include_keywords=include_keywords,
            exclude_keywords=exclude_keywords,
        )
        if min_icc is not None:
            filter_df = filter_df[filter_df["icc_mixed_absolute_single"] >= min_icc]
        if max_icc is not None:
            filter_df = filter_df[filter_df["icc_mixed_absolute_single"] <= max_icc]
        if min_cv_pct is not None:
            filter_df = filter_df[filter_df["cv_pct"] >= min_cv_pct]
        if max_cv_pct is not None:
            filter_df = filter_df[filter_df["cv_pct"] <= max_cv_pct]
        feature_keys = filter_df["feature_key"].astype(str).tolist()
        print(f"Selected feature panels after filters: {len(feature_keys)}")
        if not feature_keys:
            raise ValueError("No feature panels remain after applying filters.")

    for feature_key in feature_keys:
        plot_feature_v1_v2(
            wide_df,
            feature_key=feature_key,
            reliability_df=reliability_df,
            save_dir=save_dir,
            display_plot=display_plot,
            legend_outside=legend_outside,
            stats_outside=stats_outside,
            label_outliers=label_outliers,
            outlier_dimensions=outlier_dimensions,
            outlier_threshold=outlier_threshold,
            outlier_label_col=outlier_label_col,
            deidentify_outliers=deidentify_outliers,
            participant_id_col=participant_id_col,
            participant_id_label_col=participant_id_label_col,
            excluded_outliers_df=excluded_outliers_df,
        )
        plot_bland_altman(
            wide_df,
            feature_key=feature_key,
            reliability_df=reliability_df,
            save_dir=save_dir,
            display_plot=display_plot,
            legend_outside=legend_outside,
            stats_outside=stats_outside,
            label_outliers=label_outliers,
            outlier_dimensions=outlier_dimensions,
            outlier_threshold=outlier_threshold,
            outlier_label_col=outlier_label_col,
            deidentify_outliers=deidentify_outliers,
            participant_id_col=participant_id_col,
            participant_id_label_col=participant_id_label_col,
            excluded_outliers_df=excluded_outliers_df,
        )
