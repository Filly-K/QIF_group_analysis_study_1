"""Sex and twitch-phenotype helpers for Study 1 QIF fatigability analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy.stats import gaussian_kde
except ImportError:  # pragma: no cover - fallback for minimal environments
    gaussian_kde = None


DEFAULT_PHENOTYPE_FEATURE_KEY_CONTAINS = (
    "FT_UT_best",
    "Relaxation_1_per_2_time_ms",
)

SEX_COLORS = {
    "Female": "#d88fd7",
    "Male": "#3f7fbd",
}

TWITCH_SEX_COLORS = {
    ("Fast", "Female"): "#f0a7d8",
    ("Slow", "Female"): "#9b4c9f",
    ("Hybrid", "Female"): "#3bbbc2",
    ("Intermediate", "Female"): "#3bbbc2",
    ("Fast", "Male"): "#8dc0f0",
    ("Slow", "Male"): "#245a9b",
    ("Hybrid", "Male"): "#087f8c",
    ("Intermediate", "Male"): "#087f8c",
}


def _normalise_sex(value) -> str:
    text = str(value).strip().lower()
    if text.startswith("f"):
        return "Female"
    if text.startswith("m"):
        return "Male"
    return str(value).strip() if str(value).strip() else "Unknown"


def _sex_color(value) -> str:
    return SEX_COLORS.get(_normalise_sex(value), "#777777")


def _twitch_sex_color(twitch_phenotype, sex) -> str:
    return TWITCH_SEX_COLORS.get(
        (str(twitch_phenotype), _normalise_sex(sex)),
        _sex_color(sex),
    )


def _participant_label(row: pd.Series) -> str:
    for col in ["ID", "participant_id_label", "participant_id", "name_code"]:
        if col in row and pd.notna(row[col]):
            value = str(row[col]).strip()
            if value:
                return f"ID{value}" if col == "ID" and not value.upper().startswith("ID") else value
    return ""


def find_relaxation_half_time_feature(
    reliability_df: pd.DataFrame,
    *,
    prefer_best_replicate: bool = True,
) -> pd.DataFrame:
    """Return reliability rows matching FT-UT relaxation half-time candidates."""
    if reliability_df.empty:
        return reliability_df.copy()
    text = pd.Series("", index=reliability_df.index, dtype="object")
    for col in ["feature_key", "feature", "source_table", "variable"]:
        if col in reliability_df.columns:
            text = text + " " + reliability_df[col].fillna("").astype(str)

    mask = text.str.contains("Relaxation", case=False, regex=False) & (
        text.str.contains("1/2", case=False, regex=False)
        | text.str.contains("half", case=False, regex=False)
        | text.str.contains("1_per_2", case=False, regex=False)
    )
    out = reliability_df[mask].copy()
    if prefer_best_replicate and "source_table" in out.columns:
        best = out[out["source_table"].astype(str).str.contains("best", case=False, na=False)]
        if not best.empty:
            out = best
    if not out.empty:
        priority_text = pd.Series("", index=out.index, dtype="object")
        for col in ["feature_key", "feature", "variable"]:
            if col in out.columns:
                priority_text = priority_text + " " + out[col].fillna("").astype(str)
        exact_time = (
            priority_text.str.contains("Relaxation 1/2 time", case=False, regex=False)
            | priority_text.str.contains("Relaxation_1_per_2_time", case=False, regex=False)
        )
        if exact_time.any():
            out = out[exact_time]
    return out.reset_index(drop=True)


def extract_feature_values(
    wide_df: pd.DataFrame,
    feature_key: str,
    *,
    value_method: str = "mean",
) -> pd.DataFrame:
    """Extract participant-level V1, V2, mean, and best values for one feature."""
    df = wide_df[wide_df["feature_key"].astype(str).eq(str(feature_key))].copy()
    if df.empty:
        raise ValueError(f"No rows found for feature_key={feature_key!r}")
    for col in ["V1", "V2"]:
        if col not in df.columns:
            raise KeyError(f"wide_df must contain '{col}'.")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["visit_mean"] = df[["V1", "V2"]].mean(axis=1)
    df["visit_best"] = df[["V1", "V2"]].max(axis=1)
    if value_method == "mean":
        df["phenotype_value"] = df["visit_mean"]
    elif value_method == "best":
        df["phenotype_value"] = df["visit_best"]
    elif value_method in {"V1", "V2"}:
        df["phenotype_value"] = df[value_method]
    else:
        raise ValueError("value_method must be one of: 'mean', 'best', 'V1', 'V2'.")
    return df.reset_index(drop=True)


def categorise_twitch_phenotype(
    phenotype_df: pd.DataFrame,
    *,
    value_col: str = "phenotype_value",
    method: str = "median_whiskers",
    middle_exclusion_pct: float = 20.0,
    labels: tuple[str, str, str] = ("Fast", "Intermediate", "Slow"),
) -> pd.DataFrame:
    """Create twitch phenotype categories from relaxation half-time.

    Longer relaxation half-time is labelled Slow; shorter relaxation half-time
    is labelled Fast.

    method="median_whiskers":
        Uses the median but excludes a configurable middle percentage into an
        Intermediate band. For middle_exclusion_pct=20, the 40th-60th percentile
        is Intermediate.

    method="tertiles":
        Uses 33.3/66.7 percentile cut-points to create Fast/Intermediate/Slow.

    method="median":
        Uses a 50th percentile cut-point to create Fast/Slow groups only.
    """
    if value_col not in phenotype_df.columns:
        raise KeyError(f"phenotype_df must contain '{value_col}'.")
    if not 0 <= middle_exclusion_pct < 100:
        raise ValueError("middle_exclusion_pct must be >= 0 and < 100.")

    df = phenotype_df.copy()
    values = pd.to_numeric(df[value_col], errors="coerce")
    df["twitch_phenotype"] = pd.NA

    if method == "median":
        lower = float(np.nanpercentile(values, 50))
        upper = lower
    elif method == "median_whiskers":
        lower_pct = 50 - middle_exclusion_pct / 2
        upper_pct = 50 + middle_exclusion_pct / 2
        lower = float(np.nanpercentile(values, lower_pct))
        upper = float(np.nanpercentile(values, upper_pct))
    elif method == "tertiles":
        lower = float(np.nanpercentile(values, 100 / 3))
        upper = float(np.nanpercentile(values, 200 / 3))
    else:
        raise ValueError("method must be 'median', 'median_whiskers', or 'tertiles'.")

    fast_label, middle_label, slow_label = labels
    if method == "median":
        df.loc[values <= lower, "twitch_phenotype"] = fast_label
        df.loc[values > upper, "twitch_phenotype"] = slow_label
    else:
        df.loc[values < lower, "twitch_phenotype"] = fast_label
        df.loc[(values >= lower) & (values <= upper), "twitch_phenotype"] = middle_label
        df.loc[values > upper, "twitch_phenotype"] = slow_label
    df["twitch_cut_lower"] = lower
    df["twitch_cut_upper"] = upper
    df["twitch_split_method"] = method
    df["middle_exclusion_pct"] = middle_exclusion_pct if method == "median_whiskers" else np.nan
    return df.reset_index(drop=True)


def build_twitch_phenotype_groups(
    phenotype_reliability: pd.DataFrame,
    phenotype_wide: pd.DataFrame,
    *,
    feature_key: Optional[str] = None,
    value_method: str = "best",
    method: str = "median_whiskers",
    middle_exclusion_pct: float = 20.0,
    labels: tuple[str, str, str] = ("Fast", "Intermediate", "Slow"),
) -> pd.DataFrame:
    """Build participant-level twitch phenotype groups from FT-UT relaxation half-time."""
    if feature_key is None:
        candidates = find_relaxation_half_time_feature(
            phenotype_reliability,
            prefer_best_replicate=True,
        )
        if candidates.empty:
            raise ValueError("Could not find an FT-UT relaxation half-time feature.")
        feature_key = str(candidates.iloc[0]["feature_key"])

    values = extract_feature_values(
        phenotype_wide,
        feature_key,
        value_method=value_method,
    )
    return categorise_twitch_phenotype(
        values,
        method=method,
        middle_exclusion_pct=middle_exclusion_pct,
        labels=labels,
    )


def save_twitch_phenotype_groups(
    twitch_groups: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str = "twitch_phenotype",
) -> Path:
    """Save participant-level twitch phenotype grouping and print the path."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{prefix}_groups.csv"
    twitch_groups.to_csv(path, index=False)
    print(f"Saved twitch phenotype groups: {path}")
    return path


def plot_relaxation_v1_v2_scatter(
    phenotype_values: pd.DataFrame,
    save_dir: str | Path,
    *,
    filename: str = "ft_ut_best_relaxation_v1_v2_scatter.png",
    title: str = "FT-UT Best Replicate Half-Relaxation Time",
    units: str = "ms",
    label_points: bool = False,
    display_plot: bool = True,
) -> Path:
    """Plot V1 vs V2 best-replicate half-relaxation time, colour-coded by sex."""
    df = phenotype_values.copy()
    df["V1"] = pd.to_numeric(df["V1"], errors="coerce")
    df["V2"] = pd.to_numeric(df["V2"], errors="coerce")
    df = df.dropna(subset=["V1", "V2"])
    if df.empty:
        raise ValueError("No paired V1/V2 phenotype values available for plotting.")

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / filename

    fig, ax = plt.subplots(figsize=(6.6, 5.8), dpi=150)
    for sex in ["Female", "Male"]:
        sub = df[df.get("sex", "").map(_normalise_sex).eq(sex)] if "sex" in df else df.iloc[0:0]
        if sub.empty:
            continue
        ax.scatter(
            sub["V1"],
            sub["V2"],
            s=54,
            color=SEX_COLORS[sex],
            edgecolor="white",
            linewidth=0.7,
            alpha=0.92,
            label=f"{sex} (n={len(sub)})",
        )
        if label_points:
            for _, row in sub.iterrows():
                ax.annotate(
                    _participant_label(row),
                    (row["V1"], row["V2"]),
                    xytext=(5, 4),
                    textcoords="offset points",
                    fontsize=7,
                    color="#333333",
                )

    low = float(np.nanmin(df[["V1", "V2"]].to_numpy()))
    high = float(np.nanmax(df[["V1", "V2"]].to_numpy()))
    pad = (high - low) * 0.08 if high > low else max(abs(high) * 0.08, 1)
    ax.plot([low - pad, high + pad], [low - pad, high + pad], color="#555555", linestyle="--", linewidth=1.0)
    ax.set_xlim(low - pad, high + pad)
    ax.set_ylim(low - pad, high + pad)
    ax.set_xlabel(f"V1 best replicate relaxation 1/2 time ({units})")
    ax.set_ylabel(f"V2 best replicate relaxation 1/2 time ({units})")
    ax.set_title(title, pad=12)
    ax.grid(alpha=0.24)
    ax.legend(frameon=True, loc="upper left")
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    print(f"Saved V1/V2 relaxation scatter: {save_path}")
    if display_plot:
        plt.show()
    else:
        plt.close(fig)
    return save_path


def plot_twitch_phenotype_split(
    twitch_groups: pd.DataFrame,
    save_dir: str | Path,
    *,
    filename: str = "ft_ut_best_relaxation_twitch_split.png",
    title: str = "FT-UT Mean Best-Replicate Half-Relaxation Time",
    units: str = "ms",
    label_points: bool = True,
    display_plot: bool = True,
) -> Path:
    """Plot mean V1/V2 best-replicate phenotype values with split cut-points."""
    df = twitch_groups.copy()
    df["phenotype_value"] = pd.to_numeric(df["phenotype_value"], errors="coerce")
    df = df.dropna(subset=["phenotype_value"]).sort_values("phenotype_value").reset_index(drop=True)
    if df.empty:
        raise ValueError("No phenotype values available for plotting.")

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / filename

    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=150)
    x = np.arange(1, len(df) + 1)
    for phenotype in ["Fast", "Hybrid", "Intermediate", "Slow"]:
        for sex in ["Female", "Male"]:
            mask = df["twitch_phenotype"].astype(str).eq(phenotype) & df.get("sex", "").map(_normalise_sex).eq(sex)
            sub = df[mask]
            if sub.empty:
                continue
            sub_x = x[sub.index.to_numpy()]
            display_phenotype = "Hybrid" if phenotype == "Intermediate" else phenotype
            ax.scatter(
                sub_x,
                sub["phenotype_value"],
                s=58,
                color=_twitch_sex_color(phenotype, sex),
                edgecolor="white",
                linewidth=0.65,
                alpha=0.94,
                label=f"{display_phenotype} {sex} (n={len(sub)})",
            )
            if label_points:
                for idx, row in sub.iterrows():
                    ax.annotate(
                        _participant_label(row),
                        (x[idx], row["phenotype_value"]),
                        xytext=(0, 7),
                        textcoords="offset points",
                        fontsize=6.8,
                        color="#333333",
                        ha="center",
                    )

    lower = pd.to_numeric(df.get("twitch_cut_lower"), errors="coerce").dropna()
    upper = pd.to_numeric(df.get("twitch_cut_upper"), errors="coerce").dropna()
    split_method = str(df.get("twitch_split_method", pd.Series([""])).dropna().iloc[0])
    if not lower.empty:
        lower_value = float(lower.iloc[0])
        lower_label = "Median cut" if split_method == "median" else "Lower tertile cut"
        ax.axhline(
            lower_value,
            color="#666666",
            linestyle="--",
            linewidth=1.0,
            label=f"{lower_label} = {lower_value:.1f} {units}",
        )
    if split_method != "median" and not upper.empty:
        upper_value = float(upper.iloc[0])
        ax.axhline(
            upper_value,
            color="#333333",
            linestyle="--",
            linewidth=1.0,
            label=f"Higher tertile cut = {upper_value:.1f} {units}",
        )

    ax.set_xlabel("Participant rank by mean V1/V2 best-replicate relaxation time")
    ax.set_ylabel(f"Mean V1/V2 best-replicate relaxation 1/2 time ({units})")
    ax.set_title(title, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels([_participant_label(row) for _, row in df.iterrows()], rotation=45, ha="right", fontsize=7)
    ax.grid(axis="y", alpha=0.24)
    handles, labels = ax.get_legend_handles_labels()
    dedup = dict(zip(labels, handles))
    ax.legend(dedup.values(), dedup.keys(), frameon=True, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    print(f"Saved twitch phenotype split plot: {save_path}")
    if display_plot:
        plt.show()
    else:
        plt.close(fig)
    return save_path


def _density_curve(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if clean.size < 2:
        raise ValueError("At least two phenotype values are required for a density plot.")
    low = float(np.min(clean))
    high = float(np.max(clean))
    pad = (high - low) * 0.14 if high > low else 1.0
    x = np.linspace(low - pad, high + pad, 400)
    if gaussian_kde is not None and np.unique(clean).size > 1:
        y = gaussian_kde(clean)(x)
    else:
        counts, bins = np.histogram(clean, bins=min(8, max(3, clean.size // 3)), density=True)
        centers = (bins[:-1] + bins[1:]) / 2
        y = np.interp(x, centers, counts, left=0, right=0)
    return x, y


def plot_twitch_phenotype_distribution(
    twitch_groups: pd.DataFrame,
    save_dir: str | Path,
    *,
    filename: str,
    title: str,
    units: str = "ms",
    display_plot: bool = True,
) -> Path:
    """Plot a density curve with phenotype split regions shaded."""
    df = twitch_groups.copy()
    df["phenotype_value"] = pd.to_numeric(df["phenotype_value"], errors="coerce")
    df = df.dropna(subset=["phenotype_value"])
    if df.empty:
        raise ValueError("No phenotype values available for distribution plotting.")

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / filename

    x, y = _density_curve(df["phenotype_value"])
    y_max = float(np.nanmax(y)) if len(y) else 1.0
    lower = pd.to_numeric(df.get("twitch_cut_lower"), errors="coerce").dropna()
    upper = pd.to_numeric(df.get("twitch_cut_upper"), errors="coerce").dropna()
    lower_cut = float(lower.iloc[0]) if not lower.empty else np.nan
    upper_cut = float(upper.iloc[0]) if not upper.empty else lower_cut
    split_method = str(df.get("twitch_split_method", pd.Series([""])).dropna().iloc[0])

    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=150)
    ax.plot(x, y, color="#222222", linewidth=2.0, label="Distribution")

    if split_method == "median":
        regions = [
            ("Fast", x.min(), lower_cut, "#8dc0f0"),
            ("Slow", lower_cut, x.max(), "#9b4c9f"),
        ]
    else:
        regions = [
            ("Fast", x.min(), lower_cut, "#8dc0f0"),
            ("Hybrid", lower_cut, upper_cut, "#35b9bf"),
            ("Slow", upper_cut, x.max(), "#9b4c9f"),
        ]

    for label, start, end, color in regions:
        if not np.isfinite(start) or not np.isfinite(end):
            continue
        mask = (x >= start) & (x <= end)
        count = int(df["twitch_phenotype"].astype(str).replace({"Intermediate": "Hybrid"}).eq(label).sum())
        ax.fill_between(
            x[mask],
            y[mask],
            color=color,
            alpha=0.26,
            label=f"{label} region (n={count})",
        )

    if np.isfinite(lower_cut):
        lower_label = "Median cut" if split_method == "median" else "Lower tertile cut"
        ax.axvline(
            lower_cut,
            color="#666666",
            linestyle="--",
            linewidth=1.1,
            label=f"{lower_label} = {lower_cut:.1f} {units}",
        )
    if split_method != "median" and np.isfinite(upper_cut):
        ax.axvline(
            upper_cut,
            color="#333333",
            linestyle="--",
            linewidth=1.1,
            label=f"Higher tertile cut = {upper_cut:.1f} {units}",
        )

    for sex in ["Female", "Male"]:
        sub = df[df.get("sex", "").map(_normalise_sex).eq(sex)] if "sex" in df else df.iloc[0:0]
        if sub.empty:
            continue
        ax.scatter(
            sub["phenotype_value"],
            np.full(len(sub), y_max * 0.035),
            color=SEX_COLORS[sex],
            edgecolor="white",
            linewidth=0.55,
            s=34,
            alpha=0.9,
            label=f"{sex} observations (n={len(sub)})",
            zorder=4,
        )

    ax.set_xlabel(f"Mean V1/V2 best-replicate relaxation 1/2 time ({units})")
    ax.set_ylabel("Density")
    ax.set_ylim(0, y_max * 1.14)
    ax.set_title(title, pad=12)
    ax.grid(axis="y", alpha=0.22)
    handles, labels = ax.get_legend_handles_labels()
    dedup = dict(zip(labels, handles))
    ax.legend(dedup.values(), dedup.keys(), frameon=True, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    print(f"Saved twitch phenotype distribution plot: {save_path}")
    if display_plot:
        plt.show()
    else:
        plt.close(fig)
    return save_path


def plot_twitch_phenotype_workflow(
    phenotype_values: pd.DataFrame,
    median_groups: pd.DataFrame,
    tertile_groups: pd.DataFrame,
    save_dir: str | Path,
    *,
    display_plot: bool = True,
) -> dict[str, Path]:
    """Save the core twitch phenotype visualisation set."""
    save_dir = Path(save_dir)
    paths = {
        "v1_v2_scatter": plot_relaxation_v1_v2_scatter(
            phenotype_values,
            save_dir,
            display_plot=display_plot,
        ),
        "median_fast_slow_split": plot_twitch_phenotype_split(
            median_groups,
            save_dir,
            filename="ft_ut_best_relaxation_median_fast_slow_split.png",
            title="Median Fast/Slow Twitch Phenotype Split",
            display_plot=display_plot,
        ),
        "median_fast_slow_distribution": plot_twitch_phenotype_distribution(
            median_groups,
            save_dir,
            filename="ft_ut_best_relaxation_median_fast_slow_distribution.png",
            title="Median Fast/Slow Twitch Phenotype Distribution",
            display_plot=display_plot,
        ),
        "tertile_split": plot_twitch_phenotype_split(
            tertile_groups,
            save_dir,
            filename="ft_ut_best_relaxation_tertile_split.png",
            title="Tertile Twitch Phenotype Split",
            display_plot=display_plot,
        ),
        "tertile_distribution": plot_twitch_phenotype_distribution(
            tertile_groups,
            save_dir,
            filename="ft_ut_best_relaxation_tertile_distribution.png",
            title="Tertile Twitch Phenotype Distribution",
            display_plot=display_plot,
        ),
    }
    return paths
