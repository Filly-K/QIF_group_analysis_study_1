"""Participant ranking and percentile reporting for Study 1 total QIF torque."""

from __future__ import annotations

from pathlib import Path
import textwrap
from typing import Optional, Sequence

import numpy as np
import pandas as pd


DEFAULT_TOTAL_TORQUE_FEATURES = [
    "Total extension torque (Nm)",
    "Body-mass-normalized total torque (Nm/kg)",
    "Total torque-time integral (Nm.s)",
    "Body-mass-normalized total torque-time integral (Nm.s/kg)",
]


def _feature_filter(
    df: pd.DataFrame,
    *,
    source_tables: Optional[Sequence[str]] = ("QIF_total_torque_summary",),
    features: Optional[Sequence[str]] = None,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    out = df.copy()
    if source_tables is not None and "source_table" in out.columns:
        source_set = {str(item) for item in source_tables}
        out = out[out["source_table"].astype(str).isin(source_set)].copy()

    if features is not None:
        feature_set = {str(item) for item in features}
        out = out[out["feature"].astype(str).isin(feature_set)].copy()

    search_cols = [col for col in ["feature", "source_table", "feature_key"] if col in out.columns]
    if include_keywords:
        pattern = "|".join(str(item) for item in include_keywords)
        haystack = out[search_cols].fillna("").astype(str).agg(" ".join, axis=1)
        out = out[haystack.str.contains(pattern, case=False, regex=True)].copy()

    if exclude_keywords:
        pattern = "|".join(str(item) for item in exclude_keywords)
        haystack = out[search_cols].fillna("").astype(str).agg(" ".join, axis=1)
        out = out[~haystack.str.contains(pattern, case=False, regex=True)].copy()

    return out


def _rank_percentile(values: pd.Series, *, higher_is_better: bool = True) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if higher_is_better:
        return numeric.rank(pct=True, method="average") * 100.0
    return (1.0 - numeric.rank(pct=True, method="average")) * 100.0


def build_total_torque_rankings(
    torque_long: pd.DataFrame,
    *,
    features: Optional[Sequence[str]] = DEFAULT_TOTAL_TORQUE_FEATURES,
    source_tables: Optional[Sequence[str]] = ("QIF_total_torque_summary",),
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
    participant_col: str = "name_code",
    sex_col: str = "sex",
) -> pd.DataFrame:
    """Create participant rankings from V1/V2 mean and best-visit total torque values."""
    required = {participant_col, "visit", "feature", "feature_key", "value"}
    missing = required.difference(torque_long.columns)
    if missing:
        raise KeyError(f"torque_long is missing required columns: {sorted(missing)}")

    df = _feature_filter(
        torque_long,
        source_tables=source_tables,
        features=features,
        include_keywords=include_keywords,
        exclude_keywords=exclude_keywords,
    )
    if df.empty:
        return pd.DataFrame()

    meta_cols = [
        col
        for col in [
            participant_col,
            sex_col,
            "age",
            "height",
            "weight",
            "background type",
            "source_table",
            "feature_key",
            "feature",
        ]
        if col in df.columns
    ]
    wide = (
        df.pivot_table(
            index=meta_cols,
            columns="visit",
            values="value",
            aggfunc="mean",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    for visit in ["V1", "V2"]:
        if visit not in wide.columns:
            wide[visit] = np.nan
        wide[visit] = pd.to_numeric(wide[visit], errors="coerce")

    wide["mean_v1_v2"] = wide[["V1", "V2"]].mean(axis=1, skipna=True)
    wide["best_visit_value"] = wide[["V1", "V2"]].max(axis=1, skipna=True)
    wide["best_visit"] = np.select(
        [
            wide["V1"].gt(wide["V2"]),
            wide["V2"].gt(wide["V1"]),
            wide["V1"].eq(wide["V2"]) & wide["V1"].notna(),
        ],
        ["V1", "V2", "Tie"],
        default="",
    )
    wide["v2_minus_v1"] = wide["V2"] - wide["V1"]
    wide["pct_change_v2_minus_v1"] = np.where(
        wide["V1"].abs().gt(0),
        (wide["v2_minus_v1"] / wide["V1"].abs()) * 100.0,
        np.nan,
    )

    ranked_frames = []
    for _, feature_df in wide.groupby("feature_key", dropna=False):
        feature_df = feature_df.copy()
        feature_df["rank_mean_overall"] = feature_df["mean_v1_v2"].rank(
            ascending=False,
            method="min",
        )
        feature_df["rank_best_overall"] = feature_df["best_visit_value"].rank(
            ascending=False,
            method="min",
        )
        feature_df["percentile_mean_overall"] = _rank_percentile(feature_df["mean_v1_v2"])
        feature_df["percentile_best_overall"] = _rank_percentile(feature_df["best_visit_value"])

        if sex_col in feature_df.columns:
            feature_df["rank_mean_by_sex"] = feature_df.groupby(sex_col)["mean_v1_v2"].rank(
                ascending=False,
                method="min",
            )
            feature_df["rank_best_by_sex"] = feature_df.groupby(sex_col)["best_visit_value"].rank(
                ascending=False,
                method="min",
            )
            feature_df["percentile_mean_by_sex"] = feature_df.groupby(sex_col)["mean_v1_v2"].transform(
                _rank_percentile
            )
            feature_df["percentile_best_by_sex"] = feature_df.groupby(sex_col)["best_visit_value"].transform(
                _rank_percentile
            )

        ranked_frames.append(feature_df)

    rankings = pd.concat(ranked_frames, ignore_index=True, sort=False)
    sort_cols = ["feature", "rank_mean_overall"]
    return rankings.sort_values(sort_cols).reset_index(drop=True)


def summarise_total_torque_rankings(
    rankings: pd.DataFrame,
    *,
    value_cols: Sequence[str] = ("mean_v1_v2", "best_visit_value"),
    sex_col: str = "sex",
) -> pd.DataFrame:
    """Summarise total torque ranking distributions overall and by sex."""
    if rankings.empty:
        return pd.DataFrame()

    rows = []
    group_specs = [("Overall", rankings)]
    if sex_col in rankings.columns:
        for sex, sex_df in rankings.groupby(sex_col, dropna=False):
            label = "Unknown" if pd.isna(sex) else str(sex)
            group_specs.append((label, sex_df))

    for feature_key, feature_df in rankings.groupby("feature_key", dropna=False):
        feature = feature_df["feature"].dropna().iloc[0] if feature_df["feature"].notna().any() else feature_key
        for group_label, group_df in group_specs:
            sub = group_df[group_df["feature_key"].astype(str).eq(str(feature_key))]
            for value_col in value_cols:
                values = pd.to_numeric(sub[value_col], errors="coerce").dropna()
                if values.empty:
                    continue
                rows.append(
                    {
                        "feature_key": feature_key,
                        "feature": feature,
                        "group": group_label,
                        "value_type": value_col,
                        "n": len(values),
                        "mean": values.mean(),
                        "sd": values.std(ddof=1),
                        "median": values.median(),
                        "p10": values.quantile(0.10),
                        "p25": values.quantile(0.25),
                        "p75": values.quantile(0.75),
                        "p90": values.quantile(0.90),
                        "min": values.min(),
                        "max": values.max(),
                    }
                )
    return pd.DataFrame(rows)


def _safe_filename(value: str) -> str:
    text = str(value)
    for old, new in {
        " ": "_",
        "/": "_per_",
        "\\": "_",
        ":": "_",
        "%": "pct",
        "(": "",
        ")": "",
        ".": "",
    }.items():
        text = text.replace(old, new)
    while "__" in text:
        text = text.replace("__", "_")
    return text.strip("_")


def _sex_label(value) -> str:
    text = "" if pd.isna(value) else str(value).strip()
    if text.upper() == "F":
        return "Female"
    if text.upper() == "M":
        return "Male"
    return text or "Unknown"


def _sex_color(value) -> str:
    text = "" if pd.isna(value) else str(value).strip().upper()
    if text == "F":
        return "#b65ac0"
    if text == "M":
        return "#3f6f9f"
    return "#6f6f6f"


def _visit_colors_for_sex(value) -> dict[str, str]:
    text = "" if pd.isna(value) else str(value).strip().upper()
    if text == "F":
        return {"V1": "#d88adf", "V2": "#8f3da8"}
    if text == "M":
        return {"V1": "#78aedd", "V2": "#245f9f"}
    return {"V1": "#9aa0a6", "V2": "#4f565f"}


def plot_total_torque_histograms(
    rankings: pd.DataFrame,
    *,
    save_dir: str | Path,
    value_cols: Sequence[str] = ("mean_v1_v2", "best_visit_value"),
    bins: int = 8,
    sex_col: str = "sex",
    display_plot: bool = True,
) -> list[Path]:
    """Save overall and sex-stratified histograms with percentile reference lines."""
    if rankings.empty:
        return []

    import matplotlib.pyplot as plt

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    for feature_key, feature_df in rankings.groupby("feature_key", dropna=False):
        feature = feature_df["feature"].dropna().iloc[0] if feature_df["feature"].notna().any() else feature_key
        for value_col in value_cols:
            values = pd.to_numeric(feature_df[value_col], errors="coerce").dropna()
            if values.empty:
                continue

            fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), dpi=150)
            fig.suptitle(f"{feature}\n{value_col.replace('_', ' ').title()}", y=0.98)

            axes[0].hist(values, bins=bins, color="#90ee90", alpha=0.82, edgecolor="white")
            for pct, color in [(25, "#7d4f98"), (50, "#202020"), (75, "#7d4f98")]:
                axes[0].axvline(np.nanpercentile(values, pct), color=color, linestyle="--", linewidth=1.2)
            axes[0].set_title("All Participants")
            axes[0].set_xlabel(feature)
            axes[0].set_ylabel("Count")
            axes[0].grid(axis="y", alpha=0.22)
            axes[0].text(
                0.98,
                0.95,
                f"n = {len(values)}\nP25 = {np.nanpercentile(values, 25):.2f}\nP50 = {np.nanpercentile(values, 50):.2f}\nP75 = {np.nanpercentile(values, 75):.2f}",
                transform=axes[0].transAxes,
                ha="right",
                va="top",
                fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="#cccccc", boxstyle="round,pad=0.25"),
            )

            if sex_col in feature_df.columns:
                for sex, sex_df in feature_df.groupby(sex_col, dropna=False):
                    sex_values = pd.to_numeric(sex_df[value_col], errors="coerce").dropna()
                    if sex_values.empty:
                        continue
                    axes[1].hist(
                        sex_values,
                        bins=bins,
                        alpha=0.58,
                        color=_sex_color(sex),
                        edgecolor="white",
                        label=f"{_sex_label(sex)} (n={len(sex_values)})",
                    )
                axes[1].legend(frameon=True, loc="upper right")
            else:
                axes[1].hist(values, bins=bins, color="#90ee90", alpha=0.82, edgecolor="white")

            axes[1].set_title("By Sex")
            axes[1].set_xlabel(feature)
            axes[1].set_ylabel("Count")
            axes[1].grid(axis="y", alpha=0.22)

            fig.tight_layout()
            path = out_dir / f"hist_{_safe_filename(feature_key)}_{value_col}.png"
            fig.savefig(path, bbox_inches="tight")
            saved.append(path)
            print(f"Saved total torque histogram: {path}")
            if display_plot:
                plt.show()
            else:
                plt.close(fig)

    return saved


def _format_tick_value(value: float) -> str:
    if pd.isna(value):
        return ""
    if float(value).is_integer():
        return str(int(value))
    return f"{float(value):.1f}"


def _wrap_label(value: str, *, width: int = 28) -> str:
    text = str(value).replace("Body-mass-normalized", "BM-normalized")
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False))


def plot_completion_count_bars(
    rankings: pd.DataFrame,
    *,
    save_dir: str | Path,
    features: Optional[Sequence[str]] = (
        "Number of QIF sets reached",
        "Final set extension repetitions",
    ),
    value_cols: Sequence[str] = ("mean_v1_v2", "best_visit_value"),
    sex_col: str = "sex",
    display_plot: bool = True,
) -> list[Path]:
    """Save exact-value count plots for discrete QIF completion outcomes."""
    if rankings.empty:
        return []

    import matplotlib.pyplot as plt

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = rankings.copy()
    if features is not None:
        feature_set = {str(feature) for feature in features}
        df = df[df["feature"].astype(str).isin(feature_set)].copy()
    if df.empty:
        return []

    saved: list[Path] = []
    for feature_key, feature_df in df.groupby("feature_key", dropna=False):
        feature = feature_df["feature"].dropna().iloc[0] if feature_df["feature"].notna().any() else feature_key
        for value_col in value_cols:
            values = pd.to_numeric(feature_df[value_col], errors="coerce").dropna()
            if values.empty:
                continue

            x_values = np.array(sorted(values.unique()), dtype=float)
            x_labels = [_format_tick_value(value) for value in x_values]
            overall_counts = values.value_counts().reindex(x_values, fill_value=0)

            fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.8), dpi=150)
            fig.suptitle(f"{feature}\n{value_col.replace('_', ' ').title()}", y=0.98)

            axes[0].bar(
                x_values,
                overall_counts.values,
                width=0.72,
                color="#90ee90",
                alpha=0.86,
                edgecolor="white",
            )
            axes[0].set_title("All Participants")
            axes[0].set_xlabel(feature)
            axes[0].set_ylabel("Count")
            axes[0].set_xticks(x_values)
            axes[0].set_xticklabels(x_labels)
            axes[0].grid(axis="y", alpha=0.22)
            axes[0].text(
                0.98,
                0.95,
                f"n = {len(values)}\nP25 = {np.nanpercentile(values, 25):.2f}\nP50 = {np.nanpercentile(values, 50):.2f}\nP75 = {np.nanpercentile(values, 75):.2f}",
                transform=axes[0].transAxes,
                ha="right",
                va="top",
                fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="#cccccc", boxstyle="round,pad=0.25"),
            )

            if sex_col in feature_df.columns:
                sex_levels = list(feature_df[sex_col].dropna().drop_duplicates())
                if not sex_levels:
                    sex_levels = ["Unknown"]
                offsets = np.linspace(-0.18, 0.18, len(sex_levels)) if len(sex_levels) > 1 else [0.0]
                width = 0.32 if len(sex_levels) > 1 else 0.72
                for offset, sex in zip(offsets, sex_levels):
                    sex_values = pd.to_numeric(
                        feature_df.loc[feature_df[sex_col].eq(sex), value_col],
                        errors="coerce",
                    ).dropna()
                    sex_counts = sex_values.value_counts().reindex(x_values, fill_value=0)
                    axes[1].bar(
                        x_values + offset,
                        sex_counts.values,
                        width=width,
                        alpha=0.68,
                        color=_sex_color(sex),
                        edgecolor="white",
                        label=f"{_sex_label(sex)} (n={len(sex_values)})",
                    )
                axes[1].legend(frameon=True, loc="upper right")
            else:
                axes[1].bar(
                    x_values,
                    overall_counts.values,
                    width=0.72,
                    color="#90ee90",
                    alpha=0.86,
                    edgecolor="white",
                )

            axes[1].set_title("By Sex")
            axes[1].set_xlabel(feature)
            axes[1].set_ylabel("Count")
            axes[1].set_xticks(x_values)
            axes[1].set_xticklabels(x_labels)
            axes[1].grid(axis="y", alpha=0.22)

            fig.tight_layout()
            path = out_dir / f"counts_{_safe_filename(feature_key)}_{value_col}.png"
            fig.savefig(path, bbox_inches="tight")
            saved.append(path)
            print(f"Saved completion count plot: {path}")
            if display_plot:
                plt.show()
            else:
                plt.close(fig)

    return saved


def plot_participant_ranking_reports(
    rankings: pd.DataFrame,
    *,
    save_dir: str | Path,
    participant_col: str = "name_code",
    sex_col: str = "sex",
    value_cols: Sequence[str] = ("V1", "V2"),
    percentile_cols: Sequence[str] = (
        "percentile_mean_overall",
        "percentile_best_overall",
        "percentile_mean_by_sex",
        "percentile_best_by_sex",
    ),
    display_plot: bool = False,
) -> list[Path]:
    """Save individual participant V1/V2 charts in participant-named subfolders."""
    if rankings.empty:
        return []
    if participant_col not in rankings.columns:
        raise KeyError(f"rankings is missing participant column: {participant_col}")

    import matplotlib.pyplot as plt

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    df = rankings.copy()
    df["feature"] = df["feature"].astype(str)
    participants = sorted(df[participant_col].dropna().astype(str).unique())

    for participant in participants:
        participant_df = df[df[participant_col].astype(str).eq(participant)].copy()
        participant_df = participant_df.sort_values("feature")
        if participant_df.empty:
            continue

        participant_dir = out_dir / _safe_filename(participant)
        participant_dir.mkdir(parents=True, exist_ok=True)

        n_features = len(participant_df)
        fig_height = max(6.0, 2.35 * n_features + 1.8)
        fig = plt.figure(figsize=(14.2, fig_height), dpi=150)
        grid = fig.add_gridspec(
            n_features,
            2,
            width_ratios=[2.25, 1.95],
            wspace=0.28,
            hspace=1.45,
        )

        sex_value = (
            participant_df[sex_col].dropna().iloc[0]
            if sex_col in participant_df.columns and participant_df[sex_col].notna().any()
            else ""
        )
        colors = _visit_colors_for_sex(sex_value)
        legend_handles = []
        legend_labels = []

        for row_i, (_, row) in enumerate(participant_df.iterrows()):
            ax = fig.add_subplot(grid[row_i, 0])
            feature = str(row["feature"])
            visit_values = {
                col: pd.to_numeric(row.get(col), errors="coerce")
                for col in value_cols
                if col in participant_df.columns
            }
            visit_values = {col: value for col, value in visit_values.items() if pd.notna(value)}
            if not visit_values:
                continue

            x_positions = np.arange(len(visit_values))
            labels = list(visit_values.keys())
            values = np.array(list(visit_values.values()), dtype=float)
            bars = ax.bar(
                x_positions,
                values,
                color=[colors.get(label, "#6f6f6f") for label in labels],
                alpha=0.9,
                edgecolor="white",
                width=0.58,
            )
            if not legend_handles:
                legend_handles = list(bars)
                legend_labels = labels

            value_span = max(values.max() - min(values.min(), 0), abs(values).max() * 0.18, 1.0)
            y_low = min(0, values.min() - value_span * 0.08)
            y_high = values.max() + value_span * 0.40
            ax.set_ylim(y_low, y_high)

            for bar, value in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + value_span * 0.035,
                    f"{value:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.4,
                    color="#202020",
                )

            mean_value = pd.to_numeric(row.get("mean_v1_v2"), errors="coerce")
            best_value = pd.to_numeric(row.get("best_visit_value"), errors="coerce")
            best_visit = row.get("best_visit", "")
            annotations = []
            if pd.notna(mean_value):
                annotations.append(f"Mean {mean_value:.2f}")
            if pd.notna(best_value):
                annotations.append(f"Best {best_value:.2f} ({best_visit})")
            if annotations:
                ax.text(
                    0.98,
                    1.02,
                    " | ".join(annotations),
                    transform=ax.transAxes,
                    va="bottom",
                    ha="right",
                    fontsize=8.2,
                    color="#303030",
                    bbox=dict(facecolor="white", edgecolor="#d0d0d0", boxstyle="round,pad=0.22"),
                    clip_on=False,
                )

            ax.set_title(_wrap_label(feature, width=62), loc="center", fontsize=10.2, y=1.25, pad=0)
            ax.set_xticks(x_positions)
            ax.set_xticklabels(labels)
            ax.set_ylabel("Value")
            ax.grid(axis="y", alpha=0.22)
            try:
                ax.ticklabel_format(axis="y", style="plain", useOffset=False)
            except Exception:
                pass
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)

        table_ax = fig.add_subplot(grid[:, 1])
        table_ax.axis("off")
        sex_text = ""
        if sex_value != "":
            sex_text = f" | {_sex_label(sex_value)}"
        fig.suptitle(f"{participant}{sex_text}", y=0.995, fontsize=13.0)

        table_cols = [col for col in percentile_cols if col in participant_df.columns]
        if table_cols:
            table_rows = []
            for _, row in participant_df.iterrows():
                feature = str(row["feature"])
                mean_pct = row.get("percentile_mean_overall", np.nan)
                best_pct = row.get("percentile_best_overall", np.nan)
                sex_mean_pct = row.get("percentile_mean_by_sex", np.nan)
                sex_best_pct = row.get("percentile_best_by_sex", np.nan)
                table_rows.append(
                    [
                        _wrap_label(feature, width=22),
                        "" if pd.isna(mean_pct) else f"{mean_pct:.0f}",
                        "" if pd.isna(best_pct) else f"{best_pct:.0f}",
                        "" if pd.isna(sex_mean_pct) else f"{sex_mean_pct:.0f}",
                        "" if pd.isna(sex_best_pct) else f"{sex_best_pct:.0f}",
                    ]
                )
            table = table_ax.table(
                cellText=table_rows,
                colLabels=[
                    "Feature",
                    "Mean\nPercentile",
                    "Best\nPercentile",
                    "Sex Mean\nPercentile",
                    "Sex Best\nPercentile",
                ],
                cellLoc="left",
                colLoc="left",
                loc="center",
                bbox=[0.0, 0.08, 1.0, 0.84],
                colWidths=[0.44, 0.14, 0.14, 0.14, 0.14],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(7.8)
            table.scale(1.0, 1.65)
            for (row_idx, col_idx), cell in table.get_celld().items():
                cell.set_edgecolor("#dddddd")
                if row_idx == 0:
                    cell.set_facecolor("#f3f3f3")
                    cell.set_text_props(weight="bold")

        if legend_handles:
            fig.legend(
                legend_handles,
                legend_labels,
                frameon=True,
                loc="lower center",
                ncol=len(legend_labels),
                bbox_to_anchor=(0.36, 0.005),
            )
        fig.subplots_adjust(
            left=0.08,
            right=0.98,
            top=0.90,
            bottom=0.08,
            wspace=0.30,
            hspace=1.10,
        )

        path = participant_dir / "participant_qif_performance_report.png"
        fig.savefig(path, bbox_inches="tight")
        saved.append(path)
        print(f"Saved participant QIF report: {path}")
        if display_plot:
            plt.show()
        else:
            plt.close(fig)

    return saved


def save_total_torque_reporting_outputs(
    rankings: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str = "total_torque_reporting",
) -> None:
    """Save ranking and summary tables."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ranking_path = out_dir / f"{prefix}_participant_rankings.csv"
    summary_path = out_dir / f"{prefix}_distribution_summary.csv"
    rankings.to_csv(ranking_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"Saved total torque rankings: {ranking_path}")
    print(f"Saved total torque distribution summary: {summary_path}")
