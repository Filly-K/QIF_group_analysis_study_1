"""Reusable plotting helpers for Study 1 QIF performance analyses."""

from __future__ import annotations

import re
import hashlib
import textwrap
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


DEFAULT_SEX_COLORS = {"M": "#4C8FD5", "F": "#D95F82"}
DEFAULT_OLS_COLOR = "#238B57"
DEFAULT_STREAM_AXIS_UNITS = {
    "auc_drift": "mV·s",
    "auc_levels": "mV·s",
}


def export_step9b_focused_outputs(
    analysis: pd.DataFrame,
    screen: pd.DataFrame,
    *,
    focus_labels: Sequence[str],
    output_dir: str | Path,
    show: bool = True,
    dpi: int = 400,
) -> dict:
    """Export manuscript-style whole-QIF and terminal Db100 outputs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    panel_paths, forest_paths, rows, wide_rows = [], [], [], []
    stage_specs = [
        ("predictor_only", "Predictor only"),
        ("sex_plus_predictor", "+ Sex"),
        ("sex_nmf_start_plus_predictor", "+ Starting Db100 torque"),
        ("sex_predictor_start_plus_predictor", "+ Starting EMG magnitude"),
        ("sex_both_starts_plus_predictor", "+ Both starting magnitudes"),
    ]
    label_map = {
        "Bipolar Delta 10 avg (AUC) | Last - Second Last": (
            "EMG AUC Bipolar Delta 10 average Set Drift"
        ),
        "Bipolar Delta Half avg (AUC) | Last - Second Last": (
            "EMG AUC Bipolar Delta Half average Set Drift"
        ),
        "Delta Half B4 | Last - Second Last": "EMG PSD B4 Set Drift",
        "Delta Half HTMUs | Last - Second Last": "EMG PSD HTMU Set Drift",
        "Delta Half B5 | Last - Second Last": "EMG PSD B5 Set Drift",
    }
    focus_context = {
        "Delta Half B5 | Last - Second Last": ("Whole QIF", "Db100"),
    }

    def p_text(value):
        if pd.isna(value):
            return "NA"
        if value < 0.001:
            return "p<0.001"
        if value < 0.01:
            return "p<0.01"
        if value < 0.05:
            return "p<0.05"
        return f"p={value:.3f}"

    for label in focus_labels:
        response_window, nmf_measure = focus_context.get(label, ("Terminal", "Db100"))
        data = analysis.loc[
            analysis["response_window"].eq(response_window)
            & analysis["nmf_measure"].eq(nmf_measure)
            & analysis["mechanism_label"].eq(label)
        ].drop_duplicates("participant_id").copy()
        row_match = screen.loc[
            screen["response_window"].eq(response_window)
            & screen["nmf_measure"].eq(nmf_measure)
            & screen["mechanism_label"].eq(label)
        ]
        if data.empty or row_match.empty:
            continue
        row = row_match.iloc[0]
        data["mechanism_value"] = pd.to_numeric(data["mechanism_value"], errors="coerce")
        data["nmf_change"] = pd.to_numeric(data["nmf_change"], errors="coerce")
        data = data.dropna(subset=["mechanism_value", "nmf_change", "sex"])
        scientific_label = label_map.get(label, label.split(" | ")[0])
        is_psd = "PSD" in scientific_label
        predictor_unit = "percentage points" if is_psd else "mV·s"
        outcome_label = (
            "Whole-QIF Db100 torque change (Nm)"
            if response_window == "Whole QIF"
            else "Terminal Db100 torque change (Nm)"
        )
        contrast_label = (
            "Baseline -> Last QIF Set"
            if response_window == "Whole QIF"
            else "Second Last -> Last QIF Set"
        )
        stage = "sex_both_starts_plus_predictor"
        path = plot_ols_sex_ancova_panel(
            data, x_col="mechanism_value", y_col="nmf_change",
            x_label=f"{scientific_label} ({predictor_unit})",
            y_label=outcome_label,
            title=f"{outcome_label} ~ {scientific_label}\n{contrast_label}",
            predictor_name="Predictor",
            fdr_p=row["fdr_p_predictor_only"],
            complete_covariates=["nmf_starting_magnitude", "predictor_starting_magnitude"],
            complete_fdr_p=row["fdr_p_sex_both_starts_plus_predictor"],
            expected_complete={key: row[f"{key}_{stage}"]
                               for key in ["estimate", "p_value", "adj_r_squared", "n"]},
            output_path=output_dir / f"{safe_filename(label)}_ols_sex_ancova.png",
            show=show, dpi=dpi,
        )
        panel_paths.append(path)

        forest_rows = []
        for stage, stage_label in stage_specs:
            if pd.isna(row.get(f"estimate_{stage}", np.nan)):
                continue
            record = {
                "model_name": stage,
                "stage": stage_label,
                "estimate": row[f"estimate_{stage}"],
                "low": row[f"ci_low_{stage}"],
                "high": row[f"ci_high_{stage}"],
                "p": row[f"p_value_{stage}"],
                "fdr": row.get(f"fdr_p_{stage}", np.nan),
                "adj_r2": row[f"adj_r_squared_{stage}"],
                "n": row[f"n_{stage}"],
            }
            forest_rows.append(record)
            rows.append({
                "Predictor": scientific_label,
                "Response": outcome_label.replace(" (Nm)", ""),
                "Adjustment stage": stage_label,
                "Beta": record["estimate"], "CI low": record["low"],
                "CI high": record["high"], "p": record["p"],
                "FDR p": record["fdr"], "Adjusted R2": record["adj_r2"],
                "n": record["n"],
            })
        complete = data.dropna(
            subset=["nmf_starting_magnitude", "predictor_starting_magnitude"]
        ).copy()
        if len(complete) >= 8:
            full_fit = smf.ols(
                "nmf_change ~ C(sex, Treatment(reference='M')) + "
                "nmf_starting_magnitude + predictor_starting_magnitude + mechanism_value",
                data=complete,
            ).fit(cov_type="HC3")
            base_fit = smf.ols(
                "nmf_change ~ C(sex, Treatment(reference='M')) + "
                "nmf_starting_magnitude + predictor_starting_magnitude",
                data=complete,
            ).fit(cov_type="HC3")
            incremental_adj_r2 = full_fit.rsquared_adj - base_fit.rsquared_adj
        else:
            incremental_adj_r2 = np.nan
        for record in rows[-len(forest_rows):]:
            record["Incremental adjusted R2"] = incremental_adj_r2
        wide_rows.append({
            "Family": "EMG PSD" if is_psd else "EMG AUC",
            "Outcome": outcome_label.replace(" (Nm)", ""),
            "Characteristic": "Set drift escalation",
            "Predictor": scientific_label,
            "QIF contrast": contrast_label,
            "OLS beta": row["estimate_predictor_only"],
            "OLS FDR p": row["fdr_p_predictor_only"],
            "OLS adjusted R2": row["adj_r_squared_predictor_only"],
            "Sex p": row["p_value_sex_plus_predictor"],
            "Earlier NMF magnitude p": row["p_value_sex_nmf_start_plus_predictor"],
            "Earlier EMG magnitude p": row["p_value_sex_predictor_start_plus_predictor"],
            "Both earlier magnitudes p": row["p_value_sex_both_starts_plus_predictor"],
            "Full beta": row["estimate_sex_both_starts_plus_predictor"],
            "Full p": row["p_value_sex_both_starts_plus_predictor"],
            "Full FDR p": row["fdr_p_sex_both_starts_plus_predictor"],
            "Full adjusted R2": row["adj_r_squared_sex_both_starts_plus_predictor"],
            "Incremental adjusted R2": incremental_adj_r2,
            "n": row["n_sex_both_starts_plus_predictor"],
        })
        forest = pd.DataFrame(forest_rows).rename(columns={
            "low": "ci_low", "high": "ci_high", "p": "p_value",
            "adj_r2": "adj_r_squared",
        })
        path = bounded_output_path(output_dir / f"{safe_filename(label)}_sensitivity_forest.png")
        forest_paths.append(plot_coefficient_forest(
            forest,
            model_order=[stage for stage, _ in stage_specs],
            model_labels={stage: stage_label for stage, stage_label in stage_specs},
            title=(f"{outcome_label.replace(' (Nm)', '')} ~ {scientific_label}\n"
                   f"{contrast_label}"),
            x_label=("Standardized PSD predictor coefficient (beta) [95% CI]"
                     if is_psd else
                     "Standardized EMG AUC predictor coefficient (beta) [95% CI]"),
            output_path=path,
            show=show,
            dpi=dpi,
        ))

    table = pd.DataFrame(rows)
    csv_path = output_dir / "step9b_terminal_db100_focused_sensitivity.csv"
    table.to_csv(csv_path, index=False)
    # Expand the PSD tables beyond the plotted narrative subset. Retain every
    # non-VA relationship passing predictor-only FDR or nominal complete ANCOVA.
    focused_wide = pd.DataFrame(wide_rows)
    auc_wide = focused_wide.loc[focused_wide["Family"].eq("EMG AUC")].copy()
    psd_screen = screen.loc[
        screen["mechanism_family"].eq("EMG PSD")
        & ~screen["nmf_measure"].eq("VA")
        & (
            screen["fdr_p_predictor_only"].lt(0.05)
            | screen["p_value_sex_both_starts_plus_predictor"].lt(0.05)
        )
    ].copy()
    short_nmf_labels = {
        "Db10": "Db10 torque",
        "Db100": "Db100 torque",
        "Db10_Db100_ratio": "Db10:Db100 ratio",
        "Qtp": "potentiated twitch torque",
        "UT": "unpotentiated twitch torque",
    }
    expanded_psd_rows = []
    for _, psd_row in psd_screen.iterrows():
        matched = analysis.loc[
            analysis["response_window"].eq(psd_row["response_window"])
            & analysis["nmf_measure"].eq(psd_row["nmf_measure"])
            & analysis["mechanism_label"].eq(psd_row["mechanism_label"])
        ].drop_duplicates("participant_id").dropna(
            subset=[
                "nmf_change", "mechanism_value", "sex",
                "nmf_starting_magnitude", "predictor_starting_magnitude",
            ]
        )
        incremental = np.nan
        if len(matched) >= 8:
            full_fit = smf.ols(
                "nmf_change ~ C(sex, Treatment(reference='M')) + "
                "nmf_starting_magnitude + predictor_starting_magnitude + mechanism_value",
                data=matched,
            ).fit(cov_type="HC3")
            base_fit = smf.ols(
                "nmf_change ~ C(sex, Treatment(reference='M')) + "
                "nmf_starting_magnitude + predictor_starting_magnitude",
                data=matched,
            ).fit(cov_type="HC3")
            incremental = full_fit.rsquared_adj - base_fit.rsquared_adj
        window = psd_row["response_window"]
        predictor = label_map.get(
            psd_row["mechanism_label"],
            str(psd_row["mechanism_label"]).split(" | ")[0],
        )
        expanded_psd_rows.append({
            "Family": f"EMG PSD - {window}",
            "Outcome": (
                f"{window} "
                f"{short_nmf_labels.get(psd_row['nmf_measure'], psd_row['nmf_label'])} change"
            ),
            "Characteristic": (
                "Set level escalation" if predictor.startswith("EMG PSD Set")
                else "Set drift escalation"
            ),
            "Predictor": predictor,
            "QIF contrast": "Second Last -> Last QIF Set",
            "OLS beta": psd_row["estimate_predictor_only"],
            "OLS FDR p": psd_row["fdr_p_predictor_only"],
            "OLS adjusted R2": psd_row["adj_r_squared_predictor_only"],
            "Sex p": psd_row["p_value_sex_plus_predictor"],
            "Earlier NMF magnitude p": psd_row["p_value_sex_nmf_start_plus_predictor"],
            "Earlier EMG magnitude p": psd_row["p_value_sex_predictor_start_plus_predictor"],
            "Both earlier magnitudes p": psd_row["p_value_sex_both_starts_plus_predictor"],
            "Full beta": psd_row["estimate_sex_both_starts_plus_predictor"],
            "Full p": psd_row["p_value_sex_both_starts_plus_predictor"],
            "Full FDR p": psd_row["fdr_p_sex_both_starts_plus_predictor"],
            "Full adjusted R2": psd_row["adj_r_squared_sex_both_starts_plus_predictor"],
            "Incremental adjusted R2": incremental,
            "n": psd_row["n_sex_both_starts_plus_predictor"],
        })
    wide_table = pd.concat(
        [auc_wide, pd.DataFrame(expanded_psd_rows)],
        ignore_index=True,
        sort=False,
    )
    table_outputs = {}
    for family, source_table in wide_table.groupby("Family", sort=False):
        if family == "EMG AUC":
            slug = "auc"
            table_title = "Step 9B: EMG AUC relationships with terminal NMF responses"
        elif family.endswith("Whole QIF"):
            slug = "psd_whole_qif"
            table_title = "Step 9B: EMG PSD relationships with whole-QIF NMF responses"
        else:
            slug = "psd_terminal"
            table_title = "Step 9B: EMG PSD relationships with terminal matched NMF responses"
        source_table = source_table.drop(columns="Family").reset_index(drop=True)
        figure_table = source_table.rename(columns={
            "QIF contrast": "QIF position / contrast",
            "OLS beta": "OLS β",
            "OLS adjusted R2": "OLS adj. R²",
            "Earlier NMF magnitude p": "Earlier NMF p",
            "Earlier EMG magnitude p": "Earlier EMG p",
            "Both earlier magnitudes p": "Both starts p",
            "Full beta": "Full β",
            "Full adjusted R2": "Full adj. R²",
            "Incremental adjusted R2": "Δ adj. R²",
        })
        p_columns = [column for column in figure_table if column.endswith(" p")]
        for column in p_columns:
            figure_table[column] = figure_table[column].map(p_text)
        for column in ["OLS β", "OLS adj. R²", "Full β", "Full adj. R²", "Δ adj. R²"]:
            figure_table[column] = figure_table[column].map(
                lambda value: "NA" if pd.isna(value) else f"{value:.2f}"
            )
        figure_table["n"] = figure_table["n"].astype(int)
        wrap_widths = {
            "Outcome": 24,
            "Characteristic": 18,
            "Predictor": 30,
            "QIF position / contrast": 21,
        }
        for column, width in wrap_widths.items():
            figure_table[column] = figure_table[column].map(
                lambda value: "\n".join(textwrap.wrap(
                    str(value), width=width, break_long_words=False,
                    break_on_hyphens=False,
                ))
            )
        column_labels = [
            "\n".join(textwrap.wrap(
                str(column), width=13, break_long_words=False,
                break_on_hyphens=False,
            ))
            for column in figure_table.columns
        ]
        fig, ax = plt.subplots(figsize=(23, 2.55 + 0.68 * len(figure_table)))
        ax.axis("off")
        ax.set_title(
            table_title,
            fontsize=12.5, fontweight="bold", pad=3, y=0.93,
        )
        widths = [0.105, 0.075, 0.125, 0.105] + [0.052] * 13
        artist = ax.table(
            cellText=figure_table.values,
            colLabels=column_labels,
            cellLoc="center", colLoc="center",
            bbox=[0, 0.13, 1, 0.72], colWidths=widths,
        )
        artist.auto_set_font_size(False)
        artist.set_fontsize(8.0)
        artist.scale(1, 1.65)
        delta_values = pd.to_numeric(source_table["Incremental adjusted R2"], errors="coerce")
        delta_max = max(0.0, delta_values.max(skipna=True))
        delta_column = list(figure_table.columns).index("Δ adj. R²")
        for (row_index, column_index), cell in artist.get_celld().items():
            cell.set_edgecolor("#D0D0D0")
            cell.set_linewidth(0.55)
            if row_index == 0:
                cell.set_facecolor("#E9EEF3")
                cell.set_text_props(weight="bold")
            elif (
                column_index == delta_column
                and pd.to_numeric(
                    source_table.iloc[row_index - 1]["Full FDR p"],
                    errors="coerce",
                ) < 0.05
            ):
                value = delta_values.iloc[row_index - 1]
                scaled = 0 if pd.isna(value) or delta_max <= 0 else np.clip(value / delta_max, 0, 1)
                cell.set_facecolor(plt.cm.Greens(0.12 + 0.55 * scaled))
                cell.set_text_props(weight="bold")
            else:
                cell.set_facecolor("#F7F7F7" if row_index % 2 == 0 else "white")
            if row_index > 0 and column_index in (0, 1, 2, 3):
                cell.set_text_props(ha="left")
        ax.text(
            0, 0.085,
            "*Models add sex, the corresponding earlier NMF magnitude, and the corresponding earlier EMG magnitude. "
            "Full ANCOVA contains both earlier magnitudes; Δ adjusted R² is relative to the covariate-only model.",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.1, color="#444444",
        )
        png_path = output_dir / f"step9b_{slug}_complete_sensitivity.png"
        pdf_path = output_dir / f"step9b_{slug}_complete_sensitivity.pdf"
        csv_family = output_dir / f"step9b_{slug}_complete_sensitivity.csv"
        source_table.to_csv(csv_family, index=False)
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        table_outputs[slug] = {
            "table": source_table, "csv_path": csv_family,
            "png_path": png_path, "pdf_path": pdf_path,
        }
    return {
        "table": wide_table, "stage_table": table, "csv_path": csv_path,
        "table_outputs": table_outputs,
        "panel_paths": panel_paths, "forest_paths": forest_paths,
    }


def export_stacked_doublet_emg_outputs(
    results: Mapping,
    *,
    output_dir: str | Path,
    model_name: str = "both_starts_adjusted",
    show: bool = True,
    dpi: int = 400,
) -> dict:
    """Export adjusted interaction plots, forests, and table for Step 9C."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = results["summary"]
    fitted_models = results["fitted_models"]
    chosen = summary.loc[summary["model_name"].eq(model_name)].copy()
    interaction_paths, forest_paths = [], []
    colors = {"Db10": "#D18F2F", "Db100": "#2E8B57"}
    for _, row in chosen.iterrows():
        fitted = fitted_models.get((row["predictor_id"], model_name))
        if fitted is None:
            continue
        grid_values = np.linspace(-2.2, 2.2, 120)
        fig, ax = plt.subplots(figsize=(7.8, 5.0))
        for doublet in ["Db10", "Db100"]:
            grid = pd.DataFrame({
                "predictor_z": grid_values, "doublet_type": doublet,
                "sex": "M", "doublet_start_z": 0.0, "predictor_start_z": 0.0,
            })
            predicted = fitted.predict(grid)
            ax.plot(grid_values, predicted, color=colors[doublet], lw=2.2, label=doublet)
        ax.axhline(0, color="#9CA3AF", lw=1, alpha=0.5)
        ax.set_xlabel("Standardized terminal EMG response")
        ax.set_ylabel("Adjusted terminal doublet-torque change (z-score)")
        ax.set_title(row["predictor_label"])
        ax.legend(frameon=False)
        ax.grid(alpha=0.18)
        fig.tight_layout()
        path = bounded_output_path(output_dir / f"{safe_filename(row['predictor_id'])}_interaction.png")
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        else:
            plt.close(fig)
        interaction_paths.append(path)

        fig, ax = plt.subplots(figsize=(8.4, 3.7))
        labels = ["Db10 slope", "Db100 slope", "Db100 - Db10 interaction"]
        estimates = [row["db10_estimate"], row["db100_estimate"], row["db100_minus_db10_estimate"]]
        lows = [row["db10_ci_low"], row["db100_ci_low"], row["db100_minus_db10_ci_low"]]
        highs = [row["db10_ci_high"], row["db100_ci_high"], row["db100_minus_db10_ci_high"]]
        ypos = np.arange(3)[::-1]
        ax.errorbar(estimates, ypos,
                    xerr=[np.array(estimates)-np.array(lows), np.array(highs)-np.array(estimates)],
                    fmt="o", color="#4B5563", ecolor="#4B5563", capsize=3)
        ax.axvline(0, color="#6B7280", ls="--", alpha=0.35)
        ax.set_yticks(ypos, labels)
        ax.set_xlabel("Standardized coefficient [95% CI]")
        ax.set_title(row["predictor_label"])
        ax.grid(axis="x", alpha=0.18)
        fig.tight_layout()
        path = bounded_output_path(output_dir / f"{safe_filename(row['predictor_id'])}_forest.png")
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        else:
            plt.close(fig)
        forest_paths.append(path)
    table_path = output_dir / "step9c_doublet_slope_comparison.csv"
    summary.to_csv(table_path, index=False)
    return {"summary": summary, "table_path": table_path,
            "interaction_paths": interaction_paths, "forest_paths": forest_paths}


def build_step9c_summary_table(
    results: Mapping | pd.DataFrame,
    *,
    model_name: str = "both_starts_adjusted",
) -> pd.DataFrame:
    """Build the compact fully adjusted Step 9C slope-comparison table."""
    summary = results["summary"] if isinstance(results, Mapping) else results
    selected = summary.loc[summary["model_name"].eq(model_name)].copy()
    required = [
        "predictor_label",
        "db10_estimate", "db10_p_value",
        "db100_estimate", "db100_p_value",
        "db100_minus_db10_estimate",
        "db100_minus_db10_ci_low", "db100_minus_db10_ci_high",
        "db100_minus_db10_p_value", "interaction_fdr_p",
        "random_intercept_icc", "singular_fit",
    ]
    missing = [column for column in required if column not in selected]
    if missing:
        raise KeyError(f"Step 9C summary columns missing: {missing}")
    table = selected[required].rename(columns={
        "predictor_label": "EMG predictor",
        "db10_estimate": "Db10 beta",
        "db10_p_value": "Db10 p",
        "db100_estimate": "Db100 beta",
        "db100_p_value": "Db100 p",
        "db100_minus_db10_estimate": "Db100 - Db10 beta",
        "db100_minus_db10_ci_low": "Interaction CI low",
        "db100_minus_db10_ci_high": "Interaction CI high",
        "db100_minus_db10_p_value": "Interaction p",
        "interaction_fdr_p": "Interaction FDR p",
        "random_intercept_icc": "Random-intercept ICC",
        "singular_fit": "Singular fit",
    }).reset_index(drop=True)
    table["Db100 - Db10 beta [95% CI]"] = table.apply(
        lambda row: (
            f"{row['Db100 - Db10 beta']:.2f} "
            f"[{row['Interaction CI low']:.2f}, {row['Interaction CI high']:.2f}]"
        ),
        axis=1,
    )
    return table[[
        "EMG predictor",
        "Db10 beta", "Db10 p",
        "Db100 beta", "Db100 p",
        "Db100 - Db10 beta [95% CI]",
        "Interaction p", "Interaction FDR p",
        "Random-intercept ICC", "Singular fit",
    ]]


def style_step9c_summary_table(table: pd.DataFrame):
    """Style a Step 9C summary table for direct notebook display."""
    p_columns = [
        "Db10 p", "Db100 p", "Interaction p", "Interaction FDR p",
    ]
    return (
        table.style
        .format({
            "Db10 beta": "{:.2f}",
            "Db100 beta": "{:.2f}",
            "Random-intercept ICC": "{:.2f}",
            **{column: format_p_value for column in p_columns},
        }, na_rep="NA")
        .set_properties(subset=p_columns, **{"white-space": "nowrap"})
        .set_caption(
            "Step 9C: fully adjusted Db10-versus-Db100 slope-comparison models"
        )
    )


def export_step9c_summary_figure(
    table: pd.DataFrame,
    *,
    output_stem: str | Path,
    dpi: int = 400,
    show: bool = True,
) -> dict:
    """Export the compact Step 9C mixed-model summary as PNG, PDF, and CSV."""
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = bounded_output_path(output_stem.with_suffix(".csv"))
    table.to_csv(csv_path, index=False)

    figure_table = table.copy().rename(columns={
        "Db10 beta": "Db10 β",
        "Db100 beta": "Db100 β",
        "Db100 - Db10 beta [95% CI]": "Db100 − Db10 β [95% CI]",
    })
    for column in ["Db10 p", "Db100 p", "Interaction p", "Interaction FDR p"]:
        figure_table[column] = figure_table[column].map(format_p_value)
    for column in ["Db10 β", "Db100 β", "Random-intercept ICC"]:
        figure_table[column] = figure_table[column].map(
            lambda value: "NA" if pd.isna(value) else f"{value:.2f}"
        )
    figure_table["Singular fit"] = figure_table["Singular fit"].map(
        lambda value: "Yes" if bool(value) else "No"
    )
    figure_table["EMG predictor"] = figure_table["EMG predictor"].map(
        lambda value: "\n".join(textwrap.wrap(
            str(value), width=31, break_long_words=False,
            break_on_hyphens=False,
        ))
    )
    column_labels = [
        "\n".join(textwrap.wrap(
            str(column), width=16, break_long_words=False,
            break_on_hyphens=False,
        ))
        for column in figure_table.columns
    ]

    fig, ax = plt.subplots(figsize=(18.5, 3.2 + 0.52 * len(figure_table)))
    ax.axis("off")
    ax.set_title(
        "Step 9C: fully adjusted Db10-versus-Db100 slope-comparison models",
        fontsize=12.5, fontweight="bold", pad=3, y=0.94,
    )
    artist = ax.table(
        cellText=figure_table.values,
        colLabels=column_labels,
        cellLoc="center",
        colLoc="center",
        bbox=[0, 0.16, 1, 0.70],
        colWidths=[0.22, 0.065, 0.075, 0.065, 0.075, 0.17, 0.085, 0.09, 0.09, 0.065],
    )
    artist.auto_set_font_size(False)
    artist.set_fontsize(8.4)
    artist.scale(1, 1.55)
    for (row_index, column_index), cell in artist.get_celld().items():
        cell.set_edgecolor("#D0D0D0")
        cell.set_linewidth(0.55)
        if row_index == 0:
            cell.set_facecolor("#E9EEF3")
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("#F7F7F7" if row_index % 2 == 0 else "white")
            if column_index == 0:
                cell.set_text_props(ha="left")
    ax.text(
        0, 0.105,
        "*Models include force type × terminal EMG response, sex, corresponding earlier doublet torque, "
        "corresponding earlier EMG magnitude, and a participant random intercept. Interaction FDR p values "
        "test whether the EMG slope differs between Db10 and Db100.",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.1,
        color="#444444", wrap=True,
    )
    png_path = bounded_output_path(output_stem.with_suffix(".png"))
    pdf_path = bounded_output_path(output_stem.with_suffix(".pdf"))
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)
    return {"csv_path": csv_path, "png_path": png_path, "pdf_path": pdf_path}


def safe_filename(value: object) -> str:
    """Return a compact filesystem-safe stem."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_").lower()


def bounded_output_path(path: str | Path, *, max_length: int = 235) -> Path:
    """Shorten an overlong filename deterministically for Windows paths."""
    path = Path(path)
    if len(str(path)) <= max_length:
        return path
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:10]
    available = max(24, max_length - len(str(path.parent)) - len(path.suffix) - 13)
    return path.with_name(f"{path.stem[:available]}_{digest}{path.suffix}")


def format_p_value(value: float) -> str:
    if pd.isna(value):
        return "p=NA"
    if value < 0.001:
        return "p<0.001"
    return f"p={value:.3f}"


def format_significance_level(value: float, *, prefix: str = "p") -> str:
    """Report a corrected p-value as a conventional significance threshold."""
    if pd.isna(value):
        return f"{prefix}=NA"
    if value < 0.001:
        return f"{prefix}<0.001"
    if value < 0.01:
        return f"{prefix}<0.01"
    if value < 0.05:
        return f"{prefix}<0.05"
    return f"{prefix}={value:.3f}"


def format_qif_position(value: object) -> str:
    """Return a concise, explicit label for a QIF set or set contrast."""
    raw = re.sub(r"\s+", " ", str(value).strip())
    key = raw.lower().replace("−", "-").replace("→", "->")
    key = re.sub(r"\s*(?:->|-)\s*", " -> ", key)
    labels = {
        "first": "First QIF Set",
        "second": "Second QIF Set",
        "second last": "Second Last QIF Set",
        "last": "Last QIF Set",
        "first -> second": "First -> Second QIF Set",
        "second -> second last": "Second -> Second Last QIF Set",
        "second last -> last": "2nd Last -> Last QIF Set",
        "last -> second last": "2nd Last -> Last QIF Set",
        "last -> second": "Second -> Last QIF Set",
        "last -> first": "First -> Last QIF Set",
        "baseline -> second last": "Baseline -> Second Last QIF Set",
        "baseline -> last": "Baseline -> Last QIF Set",
        "second last -> baseline": "Baseline -> Second Last QIF Set",
        "last -> baseline": "Baseline -> Last QIF Set",
    }
    return labels.get(key, raw if "QIF" in raw.upper() else f"{raw} QIF Set")


def _prediction_frame(fitted, x_values, *, x_col, sex_col=None, sex=None, covariate_means=None):
    frame = pd.DataFrame({x_col: x_values})
    if sex_col is not None:
        frame[sex_col] = sex
    for column, mean in (covariate_means or {}).items():
        frame[column] = mean
    prediction = fitted.get_prediction(frame).summary_frame(alpha=0.05)
    return pd.DataFrame({
        x_col: x_values,
        "predicted": prediction["mean"].to_numpy(),
        "ci_low": prediction["mean_ci_lower"].to_numpy(),
        "ci_high": prediction["mean_ci_upper"].to_numpy(),
    })


def plot_ols_sex_ancova_panel(
    data: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    x_label: str,
    y_label: str,
    title: str,
    output_path: str | Path,
    predictor_name: str = "Predictor",
    qif_position: str | None = None,
    sex_col: str = "sex",
    male_code: str = "M",
    female_code: str = "F",
    sex_colors: Mapping[str, str] | None = None,
    ols_color: str = DEFAULT_OLS_COLOR,
    fdr_p: float | None = None,
    complete_covariates: Sequence[str] | None = None,
    complete_fdr_p: float | None = None,
    expected_complete: Mapping[str, float] | None = None,
    suptitle_y: float = 1.07,
    legend_y: float = 1.01,
    annotation_position: str = "top_right",
    dpi: int = 300,
    show: bool = True,
):
    """Plot OLS and complete ANCOVA (legacy function name retained).

    Complete-model lines hold continuous covariates at pooled sample means.
    Points remain raw observations. No multiplicity correction is performed here.
    """
    if complete_covariates is None:
        raise ValueError("Specify complete_covariates explicitly; sex-only fallback is disabled.")
    sex_colors = dict(DEFAULT_SEX_COLORS if sex_colors is None else sex_colors)
    covariates = list(complete_covariates or [])
    if len(set(covariates)) != len(covariates) or set(covariates) & {x_col, y_col, sex_col}:
        raise ValueError("Adjustment covariates must be distinct from predictor, outcome and sex.")
    panel = data[[x_col, y_col, sex_col, *covariates]].copy()
    panel[x_col] = pd.to_numeric(panel[x_col], errors="coerce")
    panel[y_col] = pd.to_numeric(panel[y_col], errors="coerce")
    panel[sex_col] = panel[sex_col].astype("string").str.strip().str.upper()
    for column in covariates:
        panel[column] = pd.to_numeric(panel[column], errors="coerce")
    panel = panel.replace([np.inf, -np.inf], np.nan).dropna()
    panel[sex_col] = panel[sex_col].astype(object)
    if len(panel) < 8 or panel[x_col].nunique() < 2 or panel[y_col].nunique() < 2:
        raise ValueError(f"Insufficient complete data for {title!r}.")

    ols = smf.ols(f"{y_col} ~ {x_col}", data=panel).fit(cov_type="HC3")
    ancova = smf.ols(
        f"{y_col} ~ C({sex_col}, Treatment(reference='{male_code}')) + {x_col}"
        + "".join(f" + {column}" for column in covariates),
        data=panel,
    ).fit(cov_type="HC3")
    scale = panel[x_col].std(ddof=0) / panel[y_col].std(ddof=0)
    if expected_complete is not None:
        actual = {"estimate": ancova.params[x_col] * scale,
                  "p_value": ancova.pvalues[x_col], "adj_r_squared": ancova.rsquared_adj,
                  "n": ancova.nobs}
        for key, expected in expected_complete.items():
            if key in actual and not np.isclose(actual[key], expected, rtol=1e-5, atol=1e-7):
                raise ValueError(f"Complete-model plot disagrees with saved {key}: {actual[key]} != {expected}")
    covariate_means = panel[covariates].mean().to_dict()
    x_values = np.linspace(panel[x_col].min(), panel[x_col].max(), 200)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True, sharey=True)

    for sex, sex_data in panel.groupby(sex_col, observed=True):
        axes[0].scatter(
            sex_data[x_col], sex_data[y_col], color=sex_colors.get(sex, "#777777"),
            s=32, alpha=0.84, edgecolor="white", linewidth=0.6,
            label={male_code: "Male", female_code: "Female"}.get(sex, sex),
        )
    prediction = _prediction_frame(ols, x_values, x_col=x_col)
    axes[0].plot(prediction[x_col], prediction["predicted"], color=ols_color, linewidth=1.9)
    axes[0].fill_between(
        prediction[x_col], prediction["ci_low"], prediction["ci_high"],
        color=ols_color, alpha=0.14, linewidth=0,
    )
    fdr_text = (
        "" if fdr_p is None or pd.isna(fdr_p)
        else f"; BH-FDR {format_p_value(fdr_p)}"
    )
    annotation_y = 0.04 if annotation_position == "bottom_right" else 0.97
    annotation_va = "bottom" if annotation_position == "bottom_right" else "top"
    axes[0].text(
        0.97, annotation_y,
        f"Standardised β={ols.params[x_col] * scale:.2f}; "
        f"{format_p_value(ols.pvalues[x_col])}\n"
        f"adj. R²={ols.rsquared_adj:.2f}{fdr_text}",
        transform=axes[0].transAxes, ha="right", va=annotation_va, fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
    )
    axes[0].set_title(f"A. {predictor_name}-only OLS")

    for sex in [male_code, female_code]:
        sex_data = panel[panel[sex_col].eq(sex)]
        if sex_data.empty:
            continue
        color = sex_colors.get(sex, "#777777")
        axes[1].scatter(
            sex_data[x_col], sex_data[y_col], color=color, s=32, alpha=0.35,
            edgecolor="white", linewidth=0.6,
        )
        prediction = _prediction_frame(
            ancova, x_values, x_col=x_col, sex_col=sex_col, sex=sex,
            covariate_means=covariate_means,
        )
        axes[1].plot(prediction[x_col], prediction["predicted"], color=color, linewidth=1.9)
        axes[1].fill_between(
            prediction[x_col], prediction["ci_low"], prediction["ci_high"],
            color=color, alpha=0.12, linewidth=0,
        )
    complete_fdr_text = (
        "" if complete_fdr_p is None or pd.isna(complete_fdr_p)
        else f"; BH-FDR {format_p_value(complete_fdr_p)}"
    )
    axes[1].text(
        0.97, annotation_y,
        f"Standardised β={ancova.params[x_col] * scale:.2f}; "
        f"{format_p_value(ancova.pvalues[x_col])}\nmodel adj. R²={ancova.rsquared_adj:.2f}"
        f"{complete_fdr_text}",
        transform=axes[1].transAxes, ha="right", va=annotation_va, fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
    )
    axes[1].set_title("B. Complete ANCOVA")

    axis_label = x_label
    if qif_position is not None:
        axis_label = f"{format_qif_position(qif_position)}\n{x_label}"
    for axis in axes:
        axis.set_xlabel(axis_label, wrap=True)
        axis.grid(alpha=0.18)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].set_ylabel(y_label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=2,
        frameon=False,
    )
    fig.suptitle(title, y=suptitle_y, fontsize=12)
    if complete_covariates is not None:
        fig.text(0.5, -0.065, "Panel B: conditional predictions at pooled covariate means; faint points are unadjusted observations.",
                 ha="center", fontsize=8)
    fig.tight_layout()

    output_path = bounded_output_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def plot_coefficient_forest(
    coefficients: pd.DataFrame,
    *,
    model_order: Sequence[str],
    model_labels: Mapping[str, str],
    title: str,
    x_label: str,
    output_path: str | Path,
    estimate_col: str = "estimate",
    low_col: str = "ci_low",
    high_col: str = "ci_high",
    p_col: str = "p_value",
    adjusted_r2_col: str = "adj_r_squared",
    model_col: str = "model_name",
    dpi: int = 300,
    show: bool = True,
):
    """Plot one coefficient across an explicitly ordered model hierarchy."""
    forest = coefficients[coefficients[model_col].isin(model_order)].copy()
    forest["_order"] = forest[model_col].map({name: i for i, name in enumerate(model_order)})
    forest = forest.sort_values("_order").reset_index(drop=True)
    if forest.empty:
        raise ValueError(f"No coefficient rows available for {title!r}.")

    y = np.arange(len(forest))
    colors = np.where(forest[p_col] < 0.05, "#B5476B", "#707070")
    fig, ax = plt.subplots(figsize=(9.2, max(3.8, 0.72 * len(forest) + 1.4)))
    ax.errorbar(
        forest[estimate_col], y,
        xerr=[forest[estimate_col] - forest[low_col], forest[high_col] - forest[estimate_col]],
        fmt="none", ecolor="#666666", capsize=3, linewidth=1.2,
    )
    ax.scatter(forest[estimate_col], y, c=colors, s=48, zorder=3)
    for position, row in forest.iterrows():
        ax.text(
            row[high_col], position,
            f"  beta={row[estimate_col]:.2f}; {format_p_value(row[p_col])}; "
            f"adj. R²={row[adjusted_r2_col]:.2f}",
            va="center", fontsize=8.2,
        )
    ax.axvline(
        0,
        color="#444444",
        linestyle="--",
        linewidth=1,
        alpha=0.30,
        zorder=0,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(forest[model_col].map(model_labels))
    ax.invert_yaxis()
    ax.set_xlabel(x_label)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.20)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    output_path = bounded_output_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def match_rows(frame: pd.DataFrame, selector: Mapping[str, object]) -> pd.DataFrame:
    """Select one predictor-outcome panel using explicit metadata keys."""
    mask = pd.Series(True, index=frame.index)
    for column, value in selector.items():
        if pd.isna(value):
            mask &= frame[column].isna()
        else:
            mask &= frame[column].astype(str).eq(str(value))
    return frame.loc[mask].copy()


def plot_audit_family_figures(
    *,
    summary: pd.DataFrame,
    analysis: pd.DataFrame,
    models: pd.DataFrame,
    output_root: str | Path,
    predictor_name: str,
    coefficient_name: str,
    outcome_labels: Mapping[str, str],
    outcome_order: Mapping[str, int],
    model_order: Sequence[str],
    model_labels: Mapping[str, str],
    stream_order: Mapping[str, int] | None = None,
    stream_axis_prefixes: Mapping[str, str] | None = None,
    stream_axis_units: Mapping[str, str] | None = None,
    variable_axis_labels: Mapping[str, str] | None = None,
    position_order: Mapping[str, int] | None = None,
    selector_columns: Sequence[str] = (
        "performance_outcome", "stream", "variable_clean",
        "summary_type", "summary_label",
    ),
    x_col: str = "exposure_value",
    y_col: str = "performance_value",
    variable_col: str = "variable_clean",
    position_col: str = "summary_label",
    outcome_col: str = "performance_outcome",
    fdr_flag_col: str = "unadjusted_fdr_significant",
    fdr_p_col: str = "fdr_p_exposure_only",
    forest_p_col: str = "p_value_capacity_plus_exposure",
    forest_r2_col: str = "adj_r_squared_capacity_plus_exposure",
    forest_model_term: str = "exposure_z",
    forest_min_adj_r2: float | None = 0.30,
    forest_max_p: float | None = 0.05,
    show: bool = True,
):
    """Generate FDR-selected OLS/ANCOVA panels and focused model forests."""
    output_root = Path(output_root)
    panel_dir = output_root / "ols_sex_ancova"
    forest_dir = output_root / "focused_forests"
    stream_order = {} if stream_order is None else dict(stream_order)
    stream_axis_prefixes = (
        {} if stream_axis_prefixes is None else dict(stream_axis_prefixes)
    )
    stream_axis_units = {
        **DEFAULT_STREAM_AXIS_UNITS,
        **({} if stream_axis_units is None else dict(stream_axis_units)),
    }
    position_order = {} if position_order is None else dict(position_order)
    variable_axis_labels = {} if variable_axis_labels is None else dict(variable_axis_labels)

    hits = summary.loc[summary[fdr_flag_col].fillna(False)].copy()
    hits["_stream_order"] = hits["stream"].map(stream_order).fillna(99)
    hits["_outcome_order"] = hits[outcome_col].map(outcome_order).fillna(99)
    hits["_position_order"] = hits[position_col].map(position_order).fillna(99)
    hits = hits.sort_values([
        "_stream_order", variable_col, "summary_type", "_position_order",
        "_outcome_order",
    ]).reset_index(drop=True)

    panel_paths = []
    for _, row in hits.iterrows():
        selector = {column: row[column] for column in selector_columns}
        panel = match_rows(analysis, selector)
        predictor_label = variable_axis_labels.get(str(row[variable_col]), str(row[variable_col]))
        axis_prefix = stream_axis_prefixes.get(row["stream"])
        if axis_prefix:
            predictor_label = f"{axis_prefix}: {predictor_label}"
        axis_unit = stream_axis_units.get(row["stream"])
        if axis_unit:
            predictor_label = f"{predictor_label} ({axis_unit})"
        position_label = format_qif_position(row[position_col])
        outcome_label = outcome_labels[row[outcome_col]]
        stem = safe_filename("_".join(str(selector[key]) for key in selector_columns))
        panel_paths.append(plot_ols_sex_ancova_panel(
            panel,
            x_col=x_col,
            predictor_name=predictor_name,
            y_col=y_col,
            x_label=predictor_label,
            qif_position=row[position_col],
            y_label=outcome_label,
            title=f"{outcome_label} ~ {position_label} {predictor_label}",
            fdr_p=row[fdr_p_col],
            complete_covariates=["body_mass_kg", "mvdc_peak_torque_baseline"],
            complete_fdr_p=row.get("fdr_p_complete_ancova"),
            expected_complete={key: row[f"{key}_capacity_plus_exposure"]
                               for key in ["estimate", "p_value", "adj_r_squared", "n"]},
            output_path=panel_dir / f"{stem}_ols_sex_ancova.png",
            show=show,
        ))

    # Optional display filters do not alter the FDR-selected hypothesis results.
    forest_mask = pd.Series(True, index=hits.index)
    if forest_max_p is not None:
        forest_mask &= hits[forest_p_col] < forest_max_p
    if forest_min_adj_r2 is not None:
        forest_mask &= hits[forest_r2_col] >= forest_min_adj_r2
    forest_hits = hits.loc[forest_mask].copy()
    forest_paths = []
    for _, row in forest_hits.iterrows():
        selector = {column: row[column] for column in selector_columns}
        coefficients = match_rows(models, selector)
        coefficients = coefficients.loc[
            coefficients["term"].eq(forest_model_term)
        ].copy()
        predictor_label = variable_axis_labels.get(str(row[variable_col]), str(row[variable_col]))
        axis_prefix = stream_axis_prefixes.get(row["stream"])
        if axis_prefix:
            predictor_label = f"{axis_prefix}: {predictor_label}"
        axis_unit = stream_axis_units.get(row["stream"])
        if axis_unit:
            predictor_label = f"{predictor_label} ({axis_unit})"
        position_label = format_qif_position(row[position_col])
        outcome_label = outcome_labels[row[outcome_col]]
        stem = safe_filename("_".join(str(selector[key]) for key in selector_columns))
        forest_paths.append(plot_coefficient_forest(
            coefficients,
            model_order=model_order,
            model_labels=model_labels,
            title=f"{outcome_label} ~ {position_label} {predictor_label}",
            x_label=f"Standardized {coefficient_name} coefficient (beta) [95% CI]",
            output_path=forest_dir / f"{stem}_model_forest.png",
            show=show,
        ))

    return {
        "hits": hits.drop(columns=[
            "_stream_order", "_position_order", "_outcome_order",
        ]),
        "forest_hits": forest_hits.drop(
            columns=["_stream_order", "_position_order", "_outcome_order"]
        ),
        "panel_paths": panel_paths,
        "forest_paths": forest_paths,
    }


def plot_psd_torque_preservation_figures(
    *,
    results: Mapping[str, pd.DataFrame],
    output_root: str | Path,
    outcome_labels: Mapping[str, str],
    exploratory_mvic_variables: Sequence[str] = (
        "Delta Half B4", "Delta Half B5", "Delta Half HTMUs",
    ),
    show: bool = True,
):
    """Plot focused Step 2.7 PSD findings and their adjustment sequence.

    Primary panels are selected by predictor-only FDR significance. The
    prespecified MVIC terminal-escalation panels are retained as exploratory
    only when they remain significant in the complete capacity ANCOVA.
    """
    screen = results["screen"].copy()
    analysis = results["analysis"].copy()
    models = results["models"].copy()
    output_root = Path(output_root)
    panel_dir = output_root / "ols_sex_ancova"
    forest_dir = output_root / "adjustment_forests"

    primary = screen.loc[
        screen["unadjusted_fdr_significant"].fillna(False)
    ].copy()
    primary["evidence_class"] = "FDR-retained"

    mvic_mask = screen["torque_outcome"].astype(str).str.contains(
        "MVIC", case=False, na=False
    )
    exploratory = screen.loc[
        mvic_mask
        & screen["summary_type"].eq("Trajectory contrast")
        & screen["summary_label"].eq("Last - Second Last")
        & screen["variable_clean"].isin(exploratory_mvic_variables)
        & screen["independent_in_final_pathway"].fillna(False)
        & ~screen["unadjusted_fdr_significant"].fillna(False)
    ].copy()
    exploratory["evidence_class"] = "Exploratory; not FDR-retained"

    selected = pd.concat([primary, exploratory], ignore_index=True)
    selected = selected.drop_duplicates([
        "torque_outcome", "stream", "variable_clean",
        "summary_type", "summary_label",
    ])
    selected = selected.sort_values([
        "evidence_class", "torque_outcome", "variable_clean",
    ]).reset_index(drop=True)
    if selected.empty:
        raise ValueError("No focused Step 2.7 PSD findings met the selection rules.")

    selector_columns = (
        "torque_outcome", "stream", "variable_clean",
        "summary_type", "summary_label",
    )
    model_order = [
        "emg_only",
        "sex_plus_emg",
        "body_mass_plus_emg",
        "fresh_strength_plus_emg",
        "capacity_plus_emg",
        "earlier_magnitude_plus_emg",
    ]
    model_labels = {
        "emg_only": "PSD predictor only",
        "sex_plus_emg": "Sex + PSD predictor",
        "body_mass_plus_emg": "Sex + body mass + PSD predictor",
        "fresh_strength_plus_emg": "Sex + fresh torque + PSD predictor",
        "capacity_plus_emg": (
            "Sex + body mass + fresh torque + PSD predictor"
        ),
        "earlier_magnitude_plus_emg": (
            "Full ANCOVA + earlier PSD magnitude"
        ),
    }

    panel_paths = []
    forest_paths = []
    for _, row in selected.iterrows():
        selector = {column: row[column] for column in selector_columns}
        panel = match_rows(analysis, selector)
        coefficients = match_rows(models, selector)
        coefficients = coefficients.loc[coefficients["term"].eq("emg_z")]
        outcome_label = outcome_labels.get(
            row["torque_outcome"], str(row["torque_outcome"])
        )
        position_label = format_qif_position(row["summary_label"])
        predictor_label = f"{row['variable_clean']} PSD set drift (mV²)"
        panel_title = f"{outcome_label} ~ {position_label} {predictor_label}"
        stem = safe_filename("_".join(
            str(selector[column]) for column in selector_columns
        ))
        panel_paths.append(plot_ols_sex_ancova_panel(
            panel,
            x_col="exposure_value",
            y_col="whole_qif_torque_change",
            x_label=predictor_label,
            y_label=outcome_label,
            title=panel_title,
            predictor_name="PSD predictor",
            qif_position=row["summary_label"],
            fdr_p=row["fdr_p_emg_only"],
            complete_covariates=["body_mass_kg", "pre_qif_torque"],
            complete_fdr_p=row.get("fdr_p_complete_ancova"),
            expected_complete={key: row[f"{key}_final_plus_emg"]
                               for key in ["estimate", "p_value", "adj_r_squared", "n"]},
            output_path=panel_dir / f"{stem}_ols_sex_ancova.png",
            show=show,
        ))
        forest_paths.append(plot_coefficient_forest(
            coefficients,
            model_order=model_order,
            model_labels=model_labels,
            title=panel_title,
            x_label="Standardized PSD predictor coefficient (beta) [95% CI]",
            output_path=forest_dir / f"{stem}_adjustment_forest.png",
            show=show,
        ))

    return {
        "selected": selected,
        "panel_paths": panel_paths,
        "forest_paths": forest_paths,
    }


def plot_nmf_change_torque_figures(
    *,
    results: Mapping[str, pd.DataFrame],
    output_root: str | Path,
    fdr_flag_col: str = "unadjusted_fdr_significant",
    fdr_p_col: str = "fdr_p_nmf_only",
    show: bool = True,
):
    """Plot FDR-selected NMF-change associations with torque preservation.

    Each selected association receives predictor-only and complete ANCOVA panels
    on original-unit axes with standardised coefficients, plus a forest over
    the outcome-specific adjustment hierarchy.
    """
    analysis = results["analysis"]
    models = results["models"]
    screen = results["screen"]
    output_root = Path(output_root)
    panel_dir = output_root / "ols_sex_ancova"
    forest_dir = output_root / "model_forests"

    feature_labels = {
        "Db10_terminal_change": ("Db10 torque change", "Nm"),
        "Db100_terminal_change": ("Db100 torque change", "Nm"),
        "Db10_Db100_ratio_terminal_change": ("Db10:Db100 ratio change", None),
        "UT_terminal_change": ("Unpotentiated twitch change", "Nm"),
    }
    contrast_labels = {
        "Second Last - Baseline": "Baseline -> Second Last QIF Set",
        "Last - Second Last": "Second Last -> Last QIF Set",
        "Last - Baseline": "Baseline -> Last QIF Set",
    }

    hits = screen.loc[screen[fdr_flag_col].fillna(False)].copy()
    hits["_outcome_order"] = np.where(
        hits["torque_outcome"].astype(str).str.startswith("MVDC"), 0, 1
    )
    hits["_contrast_order"] = hits["contrast"].map({
        "Second Last - Baseline": 0,
        "Last - Second Last": 1,
        "Last - Baseline": 2,
    }).fillna(99)
    hits = hits.sort_values(
        ["_outcome_order", "_contrast_order", "nmf_feature"], kind="stable"
    ).reset_index(drop=True)

    panel_paths = []
    forest_paths = []
    key_columns = ["torque_outcome", "nmf_feature", "contrast"]

    for _, hit in hits.iterrows():
        selector = {column: hit[column] for column in key_columns}
        panel = match_rows(analysis, selector).drop_duplicates("participant_id")

        predictor_label, predictor_unit = feature_labels.get(
            hit["nmf_feature"], (str(hit["nmf_label"]), None)
        )
        contrast_label = contrast_labels.get(
            hit["contrast"], format_qif_position(hit["contrast"])
        )
        is_mvdc = str(hit["torque_outcome"]).startswith("MVDC")
        contraction = "MVDC" if is_mvdc else "MVIC"
        outcome_label = f"Whole-QIF {contraction} peak-torque change (Nm)"
        unit_text = "" if predictor_unit is None else f" ({predictor_unit})"
        x_label = f"{contrast_label}\n{predictor_label}{unit_text}"
        stem = safe_filename(
            "_".join(str(selector[column]) for column in key_columns)
        )

        panel_paths.append(plot_ols_sex_ancova_panel(
            panel,
            x_col="nmf_escalation",
            y_col="torque_change",
            sex_col="sex",
            predictor_name="NMF change",
            x_label=x_label,
            y_label=outcome_label,
            title=f"{outcome_label} ~ {predictor_label}\n{contrast_label}",
            fdr_p=hit[fdr_p_col],
            complete_covariates=["body_mass_kg", "torque_baseline"],
            complete_fdr_p=hit.get("fdr_p_complete_ancova"),
            expected_complete={key: hit[f"{key}_final_plus_nmf"]
                               for key in ["estimate", "p_value", "adj_r_squared", "n"]},
            output_path=panel_dir / f"{stem}_ols_sex_ancova.png",
            show=show,
        ))

        coefficients = match_rows(models, selector)
        coefficients = coefficients.loc[coefficients["term"].eq("nmf_z")].copy()
        if is_mvdc:
            model_order = [
                "nmf_only", "sex_plus_nmf", "baseline_plus_nmf",
                "capacity_plus_nmf",
            ]
            model_labels = {
                "nmf_only": "NMF change only",
                "sex_plus_nmf": "Sex + NMF change",
                "baseline_plus_nmf": "Sex + fresh MVDC torque + NMF change",
                "capacity_plus_nmf": (
                    "Sex + fresh MVDC torque + body mass + NMF change"
                ),
            }
        else:
            model_order = [
                "nmf_only", "sex_plus_nmf", "baseline_plus_nmf",
                "capacity_plus_nmf",
            ]
            model_labels = {
                "nmf_only": "NMF change only",
                "sex_plus_nmf": "Sex + NMF change",
                "baseline_plus_nmf": "Sex + fresh MVIC torque + NMF change",
                "capacity_plus_nmf": (
                    "Sex + fresh MVIC torque + body mass + NMF change"
                ),
            }

        forest_paths.append(plot_coefficient_forest(
            coefficients,
            model_order=model_order,
            model_labels=model_labels,
            title=f"{outcome_label} ~ {predictor_label}\n{contrast_label}",
            x_label="Standardized NMF-change coefficient (beta) [95% CI]",
            output_path=forest_dir / f"{stem}_model_forest.png",
            show=show,
        ))

    return {
        "hits": hits.drop(columns=["_outcome_order", "_contrast_order"]),
        "panel_paths": panel_paths,
        "forest_paths": forest_paths,
    }


def _terminal_nmf_focus_keys(screen: pd.DataFrame) -> pd.DataFrame:
    """Return full-model FDR-retained MVIC keys for matched MVIC/MVDC plots."""
    keys = ["nmf_feature", "contrast"]
    selected = screen.loc[
        screen["torque_outcome"].astype(str).str.startswith("MVIC")
        & screen["full_state_fdr_significant"].fillna(False),
        keys,
    ].drop_duplicates()
    contrast_order = {
        "Second Last - Baseline": 0,
        "Last - Second Last": 1,
        "Last - Baseline": 2,
    }
    feature_order = {
        "Db10_terminal_change": 0,
        "Db100_terminal_change": 1,
        "Db10_Db100_ratio_terminal_change": 2,
        "UT_terminal_change": 3,
    }
    selected["_contrast_order"] = selected["contrast"].map(contrast_order)
    selected["_feature_order"] = selected["nmf_feature"].map(feature_order)
    return selected.sort_values(
        ["_contrast_order", "_feature_order"], kind="stable"
    ).drop(columns=["_contrast_order", "_feature_order"])


def plot_terminal_nmf_torque_figures(
    *,
    results: Mapping[str, pd.DataFrame],
    output_root: str | Path,
    show: bool = True,
):
    """Plot focused terminal NMF relationships and matched MVDC comparisons.

    Selection is anchored to MVIC associations that retain significance after
    full-model FDR correction. Each selected NMF contrast is then plotted for
    both MVIC and MVDC so the outcome-specific physiology remains visible.
    """
    analysis = results["analysis"]
    models = results["models"]
    screen = results["screen"]
    output_root = Path(output_root)
    panel_dir = output_root / "ols_sex_ancova"
    forest_dir = output_root / "adjustment_forests"

    feature_labels = {
        "Db10_terminal_change": ("Db10 torque change", "Nm"),
        "Db100_terminal_change": ("Db100 torque change", "Nm"),
        "Db10_Db100_ratio_terminal_change": (
            "Db10:Db100 torque ratio change", None
        ),
        "UT_terminal_change": ("Unpotentiated twitch torque change", "Nm"),
    }
    contrast_labels = {
        "Second Last - Baseline": "Baseline -> Second Last QIF Set",
        "Last - Second Last": "Second Last -> Last QIF Set",
        "Last - Baseline": "Baseline -> Last QIF Set",
    }
    model_order = [
        "nmf_only",
        "sex_plus_nmf",
        "fresh_strength_plus_nmf",
        "residual_capacity_plus_nmf",
        "both_force_states_plus_nmf",
        "full_starting_state_plus_nmf",
    ]
    focus_keys = _terminal_nmf_focus_keys(screen)
    if focus_keys.empty:
        raise ValueError(
            "No MVIC terminal-NMF associations retained full-model FDR significance."
        )

    plotted_rows = []
    panel_paths = []
    forest_paths = []
    for _, focus in focus_keys.iterrows():
        for contraction in ("MVIC", "MVDC"):
            outcome = f"{contraction}_peak_torque_terminal_change"
            selector = {
                "torque_outcome": outcome,
                "nmf_feature": focus["nmf_feature"],
                "contrast": focus["contrast"],
            }
            hit_rows = match_rows(screen, selector)
            if hit_rows.empty:
                continue
            hit = hit_rows.iloc[0]
            panel = match_rows(analysis, selector).drop_duplicates("participant_id")
            predictor_label, predictor_unit = feature_labels.get(
                focus["nmf_feature"], (str(hit.get("nmf_label", "NMF change")), None)
            )
            contrast_label = contrast_labels.get(
                focus["contrast"], format_qif_position(focus["contrast"])
            )
            unit_text = "" if predictor_unit is None else f" ({predictor_unit})"
            outcome_label = f"Terminal {contraction} peak-torque change (Nm)"
            title = f"{outcome_label} ~ {predictor_label}\n{contrast_label}"
            stem = safe_filename(
                f"{contraction}_{focus['nmf_feature']}_{focus['contrast']}"
            )

            panel_paths.append(plot_ols_sex_ancova_panel(
                panel,
                x_col="nmf_change",
                y_col="terminal_torque_change",
                predictor_name="NMF change",
                x_label=f"{contrast_label}\n{predictor_label}{unit_text}",
                y_label=outcome_label,
                title=title,
                fdr_p=hit["fdr_p_nmf_only"],
                complete_covariates=["pre_qif_torque", "second_last_torque", "nmf_start"],
                complete_fdr_p=hit["fdr_p_full_starting_state_plus_nmf"],
                expected_complete={key: hit[f"{key}_full_starting_state_plus_nmf"]
                                   for key in ["estimate", "p_value", "adj_r_squared", "n"]},
                suptitle_y=1.045,
                legend_y=0.94,
                annotation_position="bottom_right",
                output_path=panel_dir / f"{stem}_ols_sex_ancova.png",
                show=show,
            ))

            coefficients = match_rows(models, selector)
            coefficients = coefficients.loc[
                coefficients["term"].eq("nmf_change_z")
            ].copy()
            model_labels = {
                "nmf_only": "NMF change only",
                "sex_plus_nmf": "Sex + NMF change",
                "fresh_strength_plus_nmf": (
                    f"Sex + fresh {contraction} torque + NMF change"
                ),
                "residual_capacity_plus_nmf": (
                    f"Sex + Second Last {contraction} torque + NMF change"
                ),
                "both_force_states_plus_nmf": (
                    f"Sex + both {contraction} force states + NMF change"
                ),
                "full_starting_state_plus_nmf": (
                    "Sex + both force states + starting NMF + NMF change"
                ),
            }
            forest_paths.append(plot_coefficient_forest(
                coefficients,
                model_order=model_order,
                model_labels=model_labels,
                title=title,
                x_label="Standardized NMF-change coefficient (beta) [95% CI]",
                output_path=forest_dir / f"{stem}_adjustment_forest.png",
                show=show,
            ))
            plotted_rows.append(hit)

    return {
        "focus_keys": focus_keys,
        "plotted_screen": pd.DataFrame(plotted_rows).reset_index(drop=True),
        "panel_paths": panel_paths,
        "forest_paths": forest_paths,
    }


def build_terminal_nmf_sensitivity_tables(
    *,
    results: Mapping[str, pd.DataFrame],
    output_dir: str | Path | None = None,
):
    """Build matched MVIC/MVDC tables for full-FDR-retained MVIC NMF keys."""
    screen = results["screen"].copy()
    focus_keys = _terminal_nmf_focus_keys(screen)
    table = screen.merge(
        focus_keys.assign(_selected=True),
        on=["nmf_feature", "contrast"],
        how="inner",
        validate="many_to_one",
    )
    feature_labels = {
        "Db10_terminal_change": "Db10 torque change",
        "Db100_terminal_change": "Db100 torque change",
        "Db10_Db100_ratio_terminal_change": "Db10:Db100 torque ratio change",
        "UT_terminal_change": "Unpotentiated twitch torque change",
    }
    contrast_labels = {
        "Second Last - Baseline": "Baseline -> Second Last",
        "Last - Second Last": "Second Last -> Last",
        "Last - Baseline": "Baseline -> Last",
    }
    table["NMF predictor"] = table["nmf_feature"].map(feature_labels).fillna(
        table["nmf_label"]
    )
    table["QIF contrast"] = table["contrast"].map(contrast_labels).fillna(
        table["contrast"]
    )
    table = table.rename(columns={
        "estimate_nmf_only": "Predictor-only beta",
        "fdr_p_nmf_only": "Predictor-only FDR p",
        "adj_r_squared_nmf_only": "Predictor-only adjusted R2",
        "p_value_sex_plus_nmf": "Sex-adjusted p",
        "p_value_fresh_strength_plus_nmf": "Fresh-strength p",
        "p_value_residual_capacity_plus_nmf": "Residual-capacity p",
        "p_value_both_force_states_plus_nmf": "Both-force-states p",
        "estimate_full_starting_state_plus_nmf": "Full ANCOVA beta",
        "p_value_full_starting_state_plus_nmf": "Full ANCOVA p",
        "fdr_p_full_starting_state_plus_nmf": "Full ANCOVA FDR p",
        "adj_r_squared_full_starting_state_plus_nmf": (
            "Full ANCOVA adjusted R2"
        ),
        "incremental_adj_r_squared_full_starting_state_plus_nmf": (
            "Incremental adjusted R2"
        ),
    })
    columns = [
        "NMF predictor",
        "QIF contrast",
        "Predictor-only beta",
        "Predictor-only FDR p",
        "Predictor-only adjusted R2",
        "Sex-adjusted p",
        "Fresh-strength p",
        "Residual-capacity p",
        "Both-force-states p",
        "Full ANCOVA beta",
        "Full ANCOVA p",
        "Full ANCOVA FDR p",
        "Full ANCOVA adjusted R2",
        "Incremental adjusted R2",
    ]
    outputs = {}
    for contraction in ("MVIC", "MVDC"):
        selected = table.loc[
            table["torque_outcome"].astype(str).str.startswith(contraction),
            columns,
        ].copy()
        selected = selected.sort_values(
            "Incremental adjusted R2", ascending=False, kind="stable"
        ).reset_index(drop=True)
        outputs[contraction.lower()] = selected
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for contraction, frame in outputs.items():
            frame.to_csv(
                bounded_output_path(
                    output_dir / f"{contraction}_terminal_nmf_sensitivity.csv"
                ),
                index=False,
            )
    return outputs


def _terminal_emg_characteristic(stream: object, *, escalation: bool) -> str:
    stream = str(stream).lower()
    base = "Set drift" if "drift" in stream else "Set level"
    return f"{base} escalation" if escalation else base


def _terminal_emg_outcome_label(value: object) -> str:
    return "MVDC" if str(value).upper().startswith("MVDC") else "MVIC"


def build_terminal_emg_predictor_sensitivity_table(
    *,
    position_screen: pd.DataFrame,
    escalation_screen: pd.DataFrame,
    family_name: str,
    output_path: str | Path | None = None,
):
    """Combine predictor-only FDR signals from position and escalation screens."""
    rows = []
    position_hits = position_screen.loc[
        position_screen["unadjusted_fdr_significant"].fillna(False)
    ]
    for _, row in position_hits.iterrows():
        rows.append({
            "Outcome": _terminal_emg_outcome_label(row["torque_outcome"]),
            "Characteristic": _terminal_emg_characteristic(
                row["stream"], escalation=False
            ),
            "Predictor": row["variable_clean"],
            "QIF position or contrast": format_qif_position(
                row["aligned_position"]
            ),
            "OLS beta": row["estimate_emg_only"],
            "OLS FDR p": row["fdr_p_emg_only"],
            "OLS adjusted R2": row["adj_r_squared_emg_only"],
            "Sex p": row["p_value_sex_plus_emg"],
            "Fresh torque p": row["p_value_fresh_strength_plus_emg"],
            "Second Last torque p": row[
                "p_value_residual_capacity_plus_emg"
            ],
            "Both force states p": row[
                "p_value_both_force_states_plus_emg"
            ],
            "Full beta": row["estimate_both_force_states_plus_emg"],
            "Full p": row["p_value_both_force_states_plus_emg"],
            "Full FDR p": row["fdr_p_both_force_states_plus_emg"],
            "Full adjusted R2": row[
                "adj_r_squared_both_force_states_plus_emg"
            ],
            "Incremental adjusted R2": row[
                "incremental_adj_r_squared_both_force_states_plus_emg"
            ],
            "Earlier magnitude included": False,
        })

    escalation_hits = escalation_screen.loc[
        escalation_screen["unadjusted_fdr_significant"].fillna(False)
    ]
    for _, row in escalation_hits.iterrows():
        rows.append({
            "Outcome": _terminal_emg_outcome_label(row["torque_outcome"]),
            "Characteristic": _terminal_emg_characteristic(
                row["stream"], escalation=True
            ),
            "Predictor": row["variable_clean"],
            "QIF position or contrast": format_qif_position(row["contrast"]),
            "OLS beta": row["estimate_emg_only"],
            "OLS FDR p": row["fdr_p_emg_only"],
            "OLS adjusted R2": row["adj_r_squared_emg_only"],
            "Sex p": row["p_value_sex_plus_emg"],
            "Fresh torque p": row["p_value_fresh_strength_plus_emg"],
            "Second Last torque p": row[
                "p_value_residual_capacity_plus_emg"
            ],
            "Both force states p": row[
                "p_value_both_force_states_plus_emg"
            ],
            "Full beta": row["estimate_full_state_plus_emg"],
            "Full p": row["p_value_full_state_plus_emg"],
            "Full FDR p": row["fdr_p_full_state_plus_emg"],
            "Full adjusted R2": row["adj_r_squared_full_state_plus_emg"],
            "Incremental adjusted R2": row[
                "incremental_adj_r_squared_full_state_plus_emg"
            ],
            "Earlier magnitude included": True,
        })

    table = pd.DataFrame(rows)
    if not table.empty:
        outcome_order = pd.Categorical(
            table["Outcome"], categories=["MVDC", "MVIC"], ordered=True
        )
        table = (
            table.assign(_outcome_order=outcome_order)
            .sort_values(
                ["_outcome_order", "Characteristic", "OLS FDR p"],
                kind="stable",
            )
            .drop(columns="_outcome_order")
            .reset_index(drop=True)
        )
    table.attrs["family_name"] = family_name
    if output_path is not None:
        output_path = bounded_output_path(Path(output_path))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(output_path, index=False)
    return table


def build_terminal_psd_robust_sensitivity_table(
    *,
    escalation_screen: pd.DataFrame,
    output_path: str | Path | None = None,
):
    """Build the focused terminal-PSD table requiring both FDR checkpoints."""
    robust = escalation_screen.loc[
        escalation_screen["unadjusted_fdr_significant"].fillna(False)
        & escalation_screen["full_state_fdr_significant"].fillna(False)
    ].copy()
    empty_position = pd.DataFrame(columns=[
        "unadjusted_fdr_significant",
        "torque_outcome",
        "stream",
        "variable_clean",
        "aligned_position",
    ])
    table = build_terminal_emg_predictor_sensitivity_table(
        position_screen=empty_position,
        escalation_screen=robust,
        family_name="EMG PSD",
    )
    if output_path is not None:
        output_path = bounded_output_path(Path(output_path))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(output_path, index=False)
    return table


def style_terminal_emg_sensitivity_table(
    table: pd.DataFrame,
    *,
    caption: str,
):
    """Style a combined terminal EMG sensitivity table for notebook display."""
    p_columns = [column for column in table if column.endswith(" p")]
    numeric_columns = [
        "OLS beta",
        "OLS adjusted R2",
        "Full beta",
        "Full adjusted R2",
        "Incremental adjusted R2",
    ]
    formatters = {column: format_p_value for column in p_columns}
    formatters.update({column: "{:.3f}" for column in numeric_columns})
    return (
        table.style
        .format(formatters, na_rep="NA")
        .background_gradient(
            subset=["Incremental adjusted R2"], cmap="Greens", vmin=0
        )
        .set_properties(subset=p_columns, **{"white-space": "nowrap"})
        .set_caption(caption)
    )


def export_terminal_emg_sensitivity_figure(
    *,
    table: pd.DataFrame,
    title: str,
    output_stem: str | Path,
    dpi: int = 400,
    show: bool = True,
):
    """Export one terminal EMG sensitivity table as CSV, PNG, and PDF."""
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    csv_path = bounded_output_path(output_stem.with_suffix(".csv"))
    table.to_csv(csv_path, index=False)

    columns = [
        "Outcome",
        "Characteristic",
        "Predictor",
        "QIF position or contrast",
        "OLS beta",
        "OLS FDR p",
        "OLS adjusted R2",
        "Sex p",
        "Fresh torque p",
        "Second Last torque p",
        "Both force states p",
        "Full beta",
        "Full p",
        "Full FDR p",
        "Full adjusted R2",
        "Incremental adjusted R2",
    ]
    figure_table = table[columns].copy()
    labels = {
        "QIF position or contrast": "QIF position / contrast",
        "OLS beta": "OLS β",
        "OLS adjusted R2": "OLS adj. R²",
        "Fresh torque p": "Fresh p",
        "Second Last torque p": "2nd Last p",
        "Both force states p": "Both states p",
        "Full beta": "Full β",
        "Full adjusted R2": "Full adj. R²",
        "Incremental adjusted R2": "Δ adj. R²",
    }
    figure_table = figure_table.rename(columns=labels)
    p_columns = [column for column in figure_table if column.endswith(" p")]
    for column in p_columns:
        figure_table[column] = figure_table[column].map(format_p_value)
    for column in ["OLS β", "OLS adj. R²", "Full β", "Full adj. R²", "Δ adj. R²"]:
        figure_table[column] = figure_table[column].map(
            lambda value: "NA" if pd.isna(value) else f"{value:.2f}"
        )

    row_count = max(1, len(figure_table))
    fig, ax = plt.subplots(figsize=(23, 2.2 + 0.46 * row_count))
    ax.axis("off")
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=3, y=0.93)
    widths = [0.045, 0.075, 0.15, 0.12] + [0.051] * 12
    artist = ax.table(
        cellText=figure_table.values,
        colLabels=figure_table.columns,
        cellLoc="center",
        colLoc="center",
        bbox=[0, 0.09, 1, 0.77],
        colWidths=widths,
    )
    artist.auto_set_font_size(False)
    artist.set_fontsize(7.8 if row_count > 10 else 8.2)
    artist.scale(1, 1.42)
    delta_values = pd.to_numeric(
        table["Incremental adjusted R2"], errors="coerce"
    )
    delta_max = max(0.0, delta_values.max(skipna=True))
    delta_column = list(figure_table.columns).index("Δ adj. R²")
    green_cmap = plt.get_cmap("Greens")
    for (row, column), cell in artist.get_celld().items():
        cell.set_edgecolor("#D0D0D0")
        cell.set_linewidth(0.55)
        if row == 0:
            cell.set_facecolor("#E9EEF3")
            cell.set_text_props(weight="bold")
        elif column == delta_column:
            value = delta_values.iloc[row - 1]
            scaled = (
                0.0 if pd.isna(value) or delta_max <= 0
                else np.clip(value / delta_max, 0, 1)
            )
            cell.set_facecolor(green_cmap(0.12 + 0.55 * scaled))
            cell.set_text_props(weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#F7F7F7")
        else:
            cell.set_facecolor("white")
        if column in (0, 1, 2, 3) and row > 0:
            cell.set_text_props(ha="left")
    ax.text(
        0,
        0.03,
        "*All models adjust sequentially for sex, corresponding fresh torque, "
        "Second Last torque, and both force states. Full escalation models "
        "add the physiological magnitude at the start of the contrast; "
        "position models do not require this term.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.2,
        color="#444444",
    )
    png_path = bounded_output_path(output_stem.with_suffix(".png"))
    pdf_path = bounded_output_path(output_stem.with_suffix(".pdf"))
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)
    return {"csv_path": csv_path, "png_path": png_path, "pdf_path": pdf_path}


def plot_terminal_psd_escalation_figures(
    *,
    results: Mapping[str, pd.DataFrame],
    output_root: str | Path,
    show: bool = True,
):
    """Plot dual-FDR terminal PSD escalations with their adjustment forests."""
    analysis = results["analysis"]
    models = results["models"]
    screen = results["screen"]
    selected = screen.loc[
        screen["unadjusted_fdr_significant"].fillna(False)
        & screen["full_state_fdr_significant"].fillna(False)
    ].copy()
    if selected.empty:
        raise ValueError("No terminal PSD escalation passed both FDR screens.")
    selected["_outcome_order"] = selected["torque_outcome"].map(
        {
            "MVDC_peak_torque_terminal_change": 0,
            "MVIC_peak_torque_terminal_change": 1,
        }
    )
    variable_order = {
        "Set PSD MPF": 0,
        "Delta Half B3": 1,
        "Delta Half B4": 2,
        "Delta Half HTMUs": 3,
    }
    selected["_variable_order"] = selected["variable_clean"].map(
        variable_order
    ).fillna(99)
    selected = selected.sort_values(
        ["_outcome_order", "_variable_order"], kind="stable"
    ).reset_index(drop=True)

    output_root = Path(output_root)
    panel_dir = output_root / "ols_sex_ancova"
    forest_dir = output_root / "adjustment_forests"
    model_order = [
        "emg_only",
        "sex_plus_emg",
        "fresh_strength_plus_emg",
        "residual_capacity_plus_emg",
        "both_force_states_plus_emg",
        "full_state_plus_emg",
    ]
    panel_paths = []
    forest_paths = []
    key_columns = [
        "torque_outcome",
        "stream",
        "family",
        "variable_clean",
        "contrast",
        "emg_start_position",
    ]
    for _, row in selected.iterrows():
        selector = {column: row[column] for column in key_columns}
        panel = match_rows(analysis, selector).drop_duplicates("participant_id")
        contraction = _terminal_emg_outcome_label(row["torque_outcome"])
        outcome_label = f"Terminal {contraction} peak-torque change (Nm)"
        contrast_label = format_qif_position(row["contrast"])
        if row["variable_clean"] == "Set PSD MPF":
            predictor_label = "Mean power frequency change (Hz)"
        else:
            predictor_label = f"{row['variable_clean'].replace('HTMUs', 'Higher Bands')} (%) escalation (percentage points)"
        title = f"{outcome_label} ~ {predictor_label}\n{contrast_label}"
        stem = safe_filename(
            "_".join(str(selector[column]) for column in key_columns)
        )
        panel_paths.append(plot_ols_sex_ancova_panel(
            panel,
            x_col="emg_escalation",
            y_col="terminal_torque_change",
            x_label=f"{contrast_label}\n{predictor_label}",
            y_label=outcome_label,
            title=title,
            predictor_name="PSD predictor",
            fdr_p=row["fdr_p_emg_only"],
            complete_covariates=["pre_qif_torque", "second_last_torque", "emg_start"],
            complete_fdr_p=row["fdr_p_full_state_plus_emg"],
            expected_complete={key: row[f"{key}_full_state_plus_emg"]
                               for key in ["estimate", "p_value", "adj_r_squared", "n"]},
            suptitle_y=1.045,
            legend_y=0.94,
            annotation_position="bottom_right",
            output_path=panel_dir / f"{stem}_ols_sex_ancova.png",
            show=show,
        ))

        coefficients = match_rows(models, selector)
        coefficients = coefficients.loc[
            coefficients["term"].eq("emg_change_z")
        ].copy()
        model_labels = {
            "emg_only": "PSD escalation only",
            "sex_plus_emg": "Sex + PSD escalation",
            "fresh_strength_plus_emg": (
                f"Sex + fresh {contraction} torque + PSD escalation"
            ),
            "residual_capacity_plus_emg": (
                f"Sex + Second Last {contraction} torque + PSD escalation"
            ),
            "both_force_states_plus_emg": (
                f"Sex + both {contraction} force states + PSD escalation"
            ),
            "full_state_plus_emg": (
                "Sex + both force states + earlier PSD + PSD escalation"
            ),
        }
        forest_paths.append(plot_coefficient_forest(
            coefficients,
            model_order=model_order,
            model_labels=model_labels,
            title=title,
            x_label="Standardized PSD-escalation coefficient (beta) [95% CI]",
            output_path=forest_dir / f"{stem}_adjustment_forest.png",
            show=show,
        ))

    return {
        "selected": selected.drop(
            columns=["_outcome_order", "_variable_order"]
        ),
        "panel_paths": panel_paths,
        "forest_paths": forest_paths,
    }


def style_terminal_nmf_sensitivity_table(
    table: pd.DataFrame,
    *,
    caption: str,
):
    """Style a terminal-NMF sensitivity table for notebook inspection."""
    p_columns = [column for column in table if column.endswith(" p")]
    numeric_columns = [
        column for column in table
        if column.endswith(" beta") or column.endswith(" R2")
    ]
    formatters = {column: format_p_value for column in p_columns}
    formatters.update({column: "{:.3f}" for column in numeric_columns})
    return (
        table.style
        .format(formatters, na_rep="NA")
        .background_gradient(
            subset=["Incremental adjusted R2"], cmap="Greens", vmin=0
        )
        .set_properties(subset=p_columns, **{"white-space": "nowrap"})
        .set_caption(caption)
    )


def export_terminal_nmf_sensitivity_figures(
    *,
    tables: Mapping[str, pd.DataFrame],
    output_dir: str | Path,
    dpi: int = 400,
    show: bool = True,
):
    """Export matched terminal-NMF sensitivity tables as PNG, PDF, and CSV."""
    output_dir = bounded_output_path(Path(output_dir), max_length=190)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    display_labels = {
        "Predictor-only beta": "OLS β",
        "Predictor-only FDR p": "OLS FDR p",
        "Predictor-only adjusted R2": "OLS adj. R²",
        "Sex-adjusted p": "Sex p",
        "Fresh-strength p": "Fresh p",
        "Residual-capacity p": "2nd Last p",
        "Both-force-states p": "Both states p",
        "Full ANCOVA beta": "Full β",
        "Full ANCOVA p": "Full p",
        "Full ANCOVA FDR p": "Full FDR p",
        "Full ANCOVA adjusted R2": "Full adj. R²",
        "Incremental adjusted R2": "Δ adj. R²",
    }
    for contraction, table in tables.items():
        csv_path = bounded_output_path(
            output_dir / f"{contraction}_terminal_nmf_sensitivity.csv"
        )
        table.to_csv(csv_path, index=False)
        figure_table = table.rename(columns=display_labels).copy()
        p_columns = [column for column in figure_table if column.endswith(" p")]
        for column in p_columns:
            figure_table[column] = figure_table[column].map(format_p_value)
        numeric_columns = [
            column for column in figure_table
            if column in {"OLS β", "Full β"} or "R²" in column
        ]
        for column in numeric_columns:
            figure_table[column] = figure_table[column].map(
                lambda value: "NA" if pd.isna(value) else f"{value:.2f}"
            )

        row_count = max(1, len(figure_table))
        fig, ax = plt.subplots(figsize=(20.5, 2.1 + 0.52 * row_count))
        ax.axis("off")
        ax.set_title(
            f"Terminal {contraction.upper()} peak-torque preservation: "
            "NMF-change sensitivity",
            fontsize=12.5,
            fontweight="bold",
            pad=3,
            y=0.92,
        )
        widths = [0.13, 0.11] + [0.063] * (len(figure_table.columns) - 2)
        artist = ax.table(
            cellText=figure_table.values,
            colLabels=figure_table.columns,
            cellLoc="center",
            colLoc="center",
            bbox=[0, 0.09, 1, 0.76],
            colWidths=widths,
        )
        artist.auto_set_font_size(False)
        artist.set_fontsize(8.0)
        artist.scale(1, 1.45)
        delta_values = pd.to_numeric(
            table["Incremental adjusted R2"], errors="coerce"
        )
        delta_max = max(0.0, delta_values.max(skipna=True))
        delta_column = list(figure_table.columns).index("Δ adj. R²")
        green_cmap = plt.get_cmap("Greens")
        for (row, column), cell in artist.get_celld().items():
            cell.set_edgecolor("#D0D0D0")
            cell.set_linewidth(0.6)
            if row == 0:
                cell.set_facecolor("#E9EEF3")
                cell.set_text_props(weight="bold")
            elif column == delta_column:
                value = delta_values.iloc[row - 1]
                scaled = (
                    0.0 if pd.isna(value) or delta_max <= 0
                    else np.clip(value / delta_max, 0, 1)
                )
                cell.set_facecolor(green_cmap(0.12 + 0.55 * scaled))
                cell.set_text_props(weight="bold")
            elif row % 2 == 0:
                cell.set_facecolor("#F7F7F7")
            else:
                cell.set_facecolor("white")
            if column in (0, 1) and row > 0:
                cell.set_text_props(ha="left")
        ax.text(
            0,
            0.035,
            "*Full ANCOVA covariates: sex, corresponding fresh torque, "
            "Second Last torque, and the NMF magnitude at the start of the "
            "change interval. Delta adjusted R² is relative to the same "
            "covariate-only model.",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.3,
            color="#444444",
        )
        png_path = bounded_output_path(
            output_dir / f"{contraction}_terminal_nmf_sensitivity.png"
        )
        pdf_path = bounded_output_path(
            output_dir / f"{contraction}_terminal_nmf_sensitivity.pdf"
        )
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        outputs[contraction] = {
            "table": table,
            "csv_path": csv_path,
            "png_path": png_path,
            "pdf_path": pdf_path,
        }
    return outputs


def build_nmf_change_predictive_power_tables(
    *,
    results: Mapping[str, pd.DataFrame],
    output_dir: str | Path | None = None,
    include_all: bool = True,
):
    """Build separate MVDC and MVIC NMF predictive-power tables.

    Incremental adjusted R-squared is measured against sex + corresponding
    fresh torque + body mass for both MVDC and MVIC.
    """
    models = results["models"].copy()
    screen = results["screen"].copy()
    keys = ["torque_outcome", "nmf_feature", "contrast"]
    model_r2 = (
        models.drop_duplicates(keys + ["model_name"])
        .pivot(index=keys, columns="model_name", values="adj_r_squared")
        .reset_index()
    )
    table = screen.merge(model_r2, on=keys, how="left", validate="one_to_one")
    table["covariate_only_adj_r2"] = table["capacity"]
    table["full_model_adj_r2"] = table["capacity_plus_nmf"]
    table["incremental_adj_r2"] = (
        table["full_model_adj_r2"] - table["covariate_only_adj_r2"]
    )

    feature_labels = {
        "Db10_terminal_change": "Db10 torque change",
        "Db100_terminal_change": "Db100 torque change",
        "Db10_Db100_ratio_terminal_change": "Db10:Db100 ratio change",
        "UT_terminal_change": "Unpotentiated twitch change",
    }
    contrast_labels = {
        "Second Last - Baseline": "Baseline -> Second Last",
        "Last - Second Last": "Second Last -> Last",
        "Last - Baseline": "Baseline -> Last",
    }
    table["NMF predictor"] = table["nmf_feature"].map(feature_labels).fillna(
        table["nmf_label"]
    )
    table["QIF contrast"] = table["contrast"].map(contrast_labels).fillna(
        table["contrast"]
    )
    renamed = {
        "estimate_nmf_only": "Predictor-only beta",
        "p_value_nmf_only": "Predictor-only p",
        "fdr_p_nmf_only": "FDR p",
        "adj_r_squared_nmf_only": "Predictor-only adjusted R2",
        "covariate_only_adj_r2": "Covariate-only adjusted R2",
        "estimate_final_plus_nmf": "Full-model beta",
        "p_value_final_plus_nmf": "Full-model p",
        "full_model_adj_r2": "Full-model adjusted R2",
        "incremental_adj_r2": "Incremental adjusted R2",
        "unadjusted_fdr_significant": "FDR significant",
        "independent_in_final_pathway": "Persists after adjustment",
    }
    table = table.rename(columns=renamed)
    columns = [
        "NMF predictor", "QIF contrast", "Predictor-only beta",
        "Predictor-only p", "FDR p", "Predictor-only adjusted R2",
        "Covariate-only adjusted R2", "Full-model beta", "Full-model p",
        "Full-model adjusted R2", "Incremental adjusted R2",
        "FDR significant", "Persists after adjustment",
    ]
    if not include_all:
        table = table.loc[table["FDR significant"].fillna(False)].copy()

    outputs = {}
    for contraction, outcome_prefix in {"mvdc": "MVDC", "mvic": "MVIC"}.items():
        selected = table.loc[
            table["torque_outcome"].astype(str).str.startswith(outcome_prefix),
            columns,
        ].copy()
        selected = selected.sort_values(
            ["Incremental adjusted R2", "Predictor-only adjusted R2"],
            ascending=[False, False],
            kind="stable",
        ).reset_index(drop=True)
        outputs[contraction] = selected

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for contraction, frame in outputs.items():
            path = bounded_output_path(
                output_dir / f"{contraction}_nmf_change_predictive_power.csv"
            )
            frame.to_csv(path, index=False)
    return outputs


def style_nmf_predictive_power_table(table: pd.DataFrame):
    """Format an NMF predictive-power table for notebook display."""
    numeric_columns = [
        "Predictor-only beta", "Predictor-only adjusted R2",
        "Covariate-only adjusted R2", "Full-model beta",
        "Full-model adjusted R2", "Incremental adjusted R2",
    ]
    p_columns = ["Predictor-only p", "FDR p", "Full-model p"]
    formatters = {column: "{:.3f}" for column in numeric_columns}
    formatters.update({column: format_p_value for column in p_columns})
    return (
        table.style
        .format(formatters, na_rep="NA")
        .background_gradient(
            subset=["Incremental adjusted R2"], cmap="Greens", vmin=0
        )
        .set_properties(subset=p_columns, **{"white-space": "nowrap"})
        .set_caption(
            "NMF change and whole-QIF peak-torque preservation: predictive power"
        )
    )


def export_nmf_predictive_power_manuscript_tables(
    *,
    results: Mapping[str, pd.DataFrame],
    output_dir: str | Path,
    dpi: int = 400,
    show: bool = True,
):
    """Export reduced MVDC/MVIC NMF tables for manuscript use.

    Rows must pass predictor-only FDR correction and retain a significant NMF
    coefficient in the final outcome-specific adjustment model.
    """
    output_dir = bounded_output_path(Path(output_dir), max_length=190)
    output_dir.mkdir(parents=True, exist_ok=True)
    full_tables = build_nmf_change_predictive_power_tables(
        results=results, include_all=True
    )
    retained_columns = [
        "NMF predictor", "QIF contrast", "Predictor-only beta", "FDR p",
        "Predictor-only adjusted R2", "Full-model beta", "Full-model p",
        "Full-model adjusted R2", "Incremental adjusted R2",
    ]
    display_labels = {
        "NMF predictor": "NMF predictor",
        "QIF contrast": "QIF contrast",
        "Predictor-only beta": "Predictor-only β",
        "FDR p": "FDR p",
        "Predictor-only adjusted R2": "Predictor-only adjusted R²",
        "Full-model beta": "Adjusted β",
        "Full-model p": "Adjusted p",
        "Full-model adjusted R2": "Full-model adjusted R²",
        "Incremental adjusted R2": "Δ adjusted R²",
    }

    outputs = {}
    for contraction, full_table in full_tables.items():
        reduced = full_table.loc[
            full_table["FDR significant"].fillna(False)
            & full_table["Persists after adjustment"].fillna(False),
            retained_columns,
        ].copy()
        reduced = reduced.sort_values(
            ["Incremental adjusted R2", "Predictor-only adjusted R2"],
            ascending=[False, False], kind="stable",
        ).reset_index(drop=True)
        reduced = reduced.rename(columns=display_labels)

        csv_path = bounded_output_path(
            output_dir / f"{contraction}_nmf_predictive_power_manuscript.csv"
        )
        reduced.to_csv(csv_path, index=False)

        figure_table = reduced.copy()
        for column in ["Predictor-only β", "Adjusted β"]:
            figure_table[column] = figure_table[column].map(
                lambda value: "NA" if pd.isna(value) else f"{value:.2f}"
            )
        for column in [
            "Predictor-only adjusted R²", "Full-model adjusted R²",
            "Δ adjusted R²",
        ]:
            figure_table[column] = figure_table[column].map(
                lambda value: "NA" if pd.isna(value) else f"{value:.2f}"
            )
        for column in ["FDR p", "Adjusted p"]:
            figure_table[column] = figure_table[column].map(format_p_value)

        row_count = max(1, len(figure_table))
        fig, ax = plt.subplots(figsize=(15.5, 1.8 + 0.48 * row_count))
        ax.axis("off")
        title = (
            f"{contraction.upper()} peak-torque preservation: "
            "NMF predictors after FDR and ANCOVA* adjustment"
        )
        ax.set_title(title, fontsize=12, fontweight="bold", pad=2, y=0.91)
        table_artist = ax.table(
            cellText=figure_table.values,
            colLabels=figure_table.columns,
            cellLoc="center",
            colLoc="center",
            bbox=[0, 0.06, 1, 0.80],
            colWidths=[0.16, 0.17, 0.095, 0.075, 0.12, 0.08, 0.075, 0.12, 0.095],
        )
        table_artist.auto_set_font_size(False)
        table_artist.set_fontsize(8.3)
        table_artist.scale(1, 1.45)
        incremental_values = pd.to_numeric(
            reduced["Δ adjusted R²"], errors="coerce"
        )
        incremental_max = max(0.0, incremental_values.max(skipna=True))
        green_cmap = plt.get_cmap("Greens")
        for (row, column), cell in table_artist.get_celld().items():
            cell.set_edgecolor("#D0D0D0")
            cell.set_linewidth(0.6)
            if row == 0:
                cell.set_facecolor("#E9EEF3")
                cell.set_text_props(weight="bold")
            elif column == len(figure_table.columns) - 1:
                value = incremental_values.iloc[row - 1]
                scaled = (
                    0.0
                    if pd.isna(value) or incremental_max <= 0
                    else np.clip(value / incremental_max, 0, 1)
                )
                cell.set_facecolor(green_cmap(0.12 + 0.55 * scaled))
                cell.set_text_props(weight="bold")
            elif row % 2 == 0:
                cell.set_facecolor("#F7F7F7")
            else:
                cell.set_facecolor("white")
            if column in (0, 1) and row > 0:
                cell.set_text_props(ha="left")
        ancova_covariates = (
            "sex, fresh MVDC peak torque, and body mass"
            if contraction == "mvdc"
            else "sex, fresh MVIC peak torque, and body mass"
        )
        ax.text(
            0,
            0.01,
            f"*ANCOVA covariates: {ancova_covariates}.",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8,
            color="#444444",
        )
        fig.tight_layout()

        png_path = bounded_output_path(
            output_dir / f"{contraction}_nmf_predictive_power_manuscript.png"
        )
        pdf_path = bounded_output_path(
            output_dir / f"{contraction}_nmf_predictive_power_manuscript.pdf"
        )
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        outputs[contraction] = {
            "table": reduced,
            "csv_path": csv_path,
            "png_path": png_path,
            "pdf_path": pdf_path,
        }
    return outputs


def build_nmf_nominal_sensitivity_table(
    *,
    summary: pd.DataFrame,
    output_path: str | Path | None = None,
):
    """Build a reduced table for nominal Step 1.4 NMF associations."""
    table = summary.loc[summary["unadjusted_p_lt_0_05"].fillna(False)].copy()
    feature_labels = {
        "Db10_terminal_change": "Db10 torque change",
        "Db100_terminal_change": "Db100 torque change",
        "Db10_Db100_ratio_terminal_change": "Db10:Db100 ratio change",
        "UT_terminal_change": "Unpotentiated twitch change",
    }
    contrast_labels = {
        "Second Last - Baseline": "Baseline -> Second Last",
        "Last - Second Last": "Second Last -> Last",
        "Last - Baseline": "Baseline -> Last",
    }
    table["NMF predictor"] = table["nmf_feature"].map(feature_labels).fillna(
        table["nmf_label"]
    )
    table["QIF contrast"] = table["contrast"].map(contrast_labels).fillna(
        table["contrast"]
    )
    table["Outcome"] = table["outcome"].replace({
        "Total extension repetitions": "Extension repetitions",
    })
    table = table.rename(columns={
        "estimate_nmf_only": "Predictor-only β",
        "p_value_nmf_only": "Nominal p",
        "fdr_p_nmf_only": "FDR p",
        "adj_r_squared_nmf_only": "Predictor-only adjusted R²",
        "p_value_sex_plus_nmf": "Sex-adjusted p",
        "p_value_body_mass_plus_nmf": "Sex + body mass p",
        "p_value_fresh_strength_plus_nmf": "Sex + fresh MVDC p",
        "p_value_capacity_plus_nmf": "Complete capacity p",
        "p_value_earlier_magnitude_plus_nmf": "Earlier NMF magnitude p",
    })
    columns = [
        "NMF predictor", "QIF contrast", "Outcome", "Predictor-only β",
        "Nominal p", "FDR p", "Predictor-only adjusted R²",
        "Sex-adjusted p", "Sex + body mass p", "Sex + fresh MVDC p",
        "Complete capacity p", "Earlier NMF magnitude p",
    ]
    table = table[columns].sort_values(
        ["Nominal p", "Predictor-only adjusted R²"],
        ascending=[True, False], kind="stable",
    ).reset_index(drop=True)
    if output_path is not None:
        output_path = bounded_output_path(Path(output_path))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(output_path, index=False)
    return table


def style_nmf_nominal_sensitivity_table(table: pd.DataFrame):
    """Style the reduced nominal NMF sensitivity table for a notebook."""
    p_columns = [column for column in table.columns if column.endswith(" p")]
    return (
        table.style
        .format({
            "Predictor-only β": "{:.2f}",
            "Predictor-only adjusted R²": "{:.2f}",
            **{column: format_p_value for column in p_columns},
        }, na_rep="NA")
        .background_gradient(
            subset=["Predictor-only adjusted R²"], cmap="Greens", vmin=0
        )
        .set_properties(subset=p_columns, **{"white-space": "nowrap"})
        .set_caption(
            "Nominal NMF-change associations with accumulated QIF performance"
        )
    )


def export_nmf_nominal_sensitivity_figure(
    *,
    table: pd.DataFrame,
    output_dir: str | Path,
    dpi: int = 400,
    show: bool = True,
):
    """Export the reduced nominal NMF sensitivity table as PNG and PDF."""
    output_dir = bounded_output_path(Path(output_dir), max_length=190)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_table = table[[
        "NMF predictor", "QIF contrast", "Outcome", "Predictor-only β",
        "Nominal p", "FDR p", "Predictor-only adjusted R²",
        "Complete capacity p",
    ]].copy().rename(columns={
        "Complete capacity p": "Full ANCOVA p",
    })
    for column in ["Predictor-only β", "Predictor-only adjusted R²"]:
        figure_table[column] = figure_table[column].map(
            lambda value: "NA" if pd.isna(value) else f"{value:.2f}"
        )
    p_columns = [column for column in figure_table.columns if column.endswith(" p")]
    for column in p_columns:
        figure_table[column] = figure_table[column].map(format_p_value)

    fig, ax = plt.subplots(figsize=(13.8, 4.8))
    ax.axis("off")
    ax.set_title(
        "NMF-change predictors of extension repetitions: nominal associations",
        fontsize=12, fontweight="bold", pad=2, y=0.93,
    )
    table_artist = ax.table(
        cellText=figure_table.values,
        colLabels=figure_table.columns,
        cellLoc="center", colLoc="center",
        bbox=[0, 0.13, 1, 0.74],
        colWidths=[0.18, 0.17, 0.13, 0.09, 0.08, 0.08, 0.14, 0.11],
    )
    table_artist.auto_set_font_size(False)
    table_artist.set_fontsize(7.8)
    incremental_values = pd.to_numeric(
        table["Predictor-only adjusted R²"], errors="coerce"
    )
    maximum = max(0.0, incremental_values.max(skipna=True))
    green_cmap = plt.get_cmap("Greens")
    r2_column = list(figure_table.columns).index("Predictor-only adjusted R²")
    for (row, column), cell in table_artist.get_celld().items():
        cell.set_edgecolor("#D0D0D0")
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("#E9EEF3")
            cell.set_text_props(weight="bold")
        elif column == r2_column:
            value = incremental_values.iloc[row - 1]
            scaled = (
                0.0 if pd.isna(value) or maximum <= 0
                else np.clip(value / maximum, 0, 1)
            )
            cell.set_facecolor(green_cmap(0.12 + 0.55 * scaled))
            cell.set_text_props(weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#F7F7F7")
        else:
            cell.set_facecolor("white")
        if column in (0, 1, 2) and row > 0:
            cell.set_text_props(ha="left")

    ax.text(
        0, 0.045,
        "No association passed FDR correction. *Full ANCOVA covariates: "
        "sex, body mass, and fresh MVDC peak torque.",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
        color="#444444",
    )
    fig.tight_layout()
    png_path = bounded_output_path(output_dir / "step1_4_nmf_nominal_sensitivity.png")
    pdf_path = bounded_output_path(output_dir / "step1_4_nmf_nominal_sensitivity.pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)
    return {"png_path": png_path, "pdf_path": pdf_path}


def build_emg_full_ancova_tables(
    *,
    results: Mapping[str, pd.DataFrame],
    output_dir: str | Path | None = None,
    require_full_ancova_significance: bool = True,
):
    """Build strict FDR + full-ANCOVA EMG tables by metric characteristic."""
    summary = results["summary"].copy()
    summary["Characteristic"] = np.select(
        [
            summary["summary_type"].astype(str).eq("Trajectory contrast"),
            summary["stream"].astype(str).str.endswith("_drift"),
            summary["stream"].astype(str).str.endswith("_levels"),
        ],
        ["Trajectory", "Set Drift", "Set Level"],
        default=summary["summary_type"].astype(str),
    )
    selected = summary["unadjusted_fdr_significant"].fillna(False)
    if require_full_ancova_significance:
        selected &= summary["p_value_capacity_plus_exposure"] < 0.05
    strict = summary.loc[selected].copy()
    strict["Predictor"] = strict["variable_clean"].astype(str)
    strict["QIF position or contrast"] = strict["summary_label"].map(
        format_qif_position
    )
    strict["Outcome"] = strict["performance_outcome"].replace({
        "Total torque-time integral (Nm.s)": "Total TTI (Nm.s)",
        "Body-mass-normalized total torque-time integral (Nm.s/kg)": (
            "BM-normalized Total TTI (Nm.s/kg)"
        ),
        "Total extension repetitions": "Extension repetitions",
    })
    strict = strict.rename(columns={
        "estimate_exposure_only": "Predictor-only β",
        "p_value_exposure_only": "Predictor-only p",
        "fdr_p_exposure_only": "FDR p",
        "adj_r_squared_exposure_only": "Predictor-only adjusted R²",
        "estimate_capacity_plus_exposure": "Full ANCOVA β",
        "p_value_capacity_plus_exposure": "Full ANCOVA p",
        "fdr_p_complete_ancova": "Full ANCOVA FDR p",
        "adj_r_squared_capacity_plus_exposure": "Full ANCOVA adjusted R²",
        "p_value_earlier_magnitude_plus_exposure": "Earlier-magnitude p",
    })
    base_columns = [
        "Predictor", "QIF position or contrast", "Outcome",
        "Predictor-only β", "Predictor-only p", "FDR p",
        "Predictor-only adjusted R²", "Full ANCOVA β", "Full ANCOVA p",
        "Full ANCOVA adjusted R²",
    ]
    outputs = {}
    for characteristic in ["Set Drift", "Set Level", "Trajectory"]:
        columns = list(base_columns)
        if characteristic == "Trajectory":
            columns.append("Earlier-magnitude p")
        frame = strict.loc[
            strict["Characteristic"].eq(characteristic), columns
        ].copy()
        frame = frame.sort_values(
            ["Full ANCOVA adjusted R²", "FDR p"],
            ascending=[False, True], kind="stable",
        ).reset_index(drop=True)
        outputs[characteristic] = frame
        if output_dir is not None and not frame.empty:
            destination = bounded_output_path(
                Path(output_dir)
                / f"{safe_filename(characteristic)}_full_ancova.csv"
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(destination, index=False)
    return outputs


def style_emg_full_ancova_table(table: pd.DataFrame, *, caption: str):
    """Style one strict EMG full-ANCOVA table for notebook display."""
    p_columns = [column for column in table.columns if column.endswith(" p")]
    numeric_columns = [
        "Predictor-only β", "Predictor-only adjusted R²",
        "Full ANCOVA β", "Full ANCOVA adjusted R²",
    ]
    return (
        table.style
        .format({
            **{column: "{:.2f}" for column in numeric_columns},
            **{column: format_p_value for column in p_columns},
        }, na_rep="NA")
        .background_gradient(
            subset=["Full ANCOVA adjusted R²"], cmap="Greens", vmin=0
        )
        .set_properties(subset=p_columns, **{"white-space": "nowrap"})
        .set_caption(caption)
    )


def export_emg_full_ancova_figures(
    *,
    tables: Mapping[str, pd.DataFrame],
    family_label: str,
    output_dir: str | Path,
    dpi: int = 400,
    show: bool = True,
    require_full_ancova_significance: bool = True,
):
    """Export separate manuscript tables for EMG drift, level, and trajectory."""
    output_dir = bounded_output_path(Path(output_dir), max_length=190)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for characteristic, table in tables.items():
        if table.empty:
            outputs[characteristic] = None
            continue
        figure_table = table.copy()
        numeric_columns = [
            "Predictor-only β", "Predictor-only adjusted R²",
            "Full ANCOVA β", "Full ANCOVA adjusted R²",
        ]
        for column in numeric_columns:
            figure_table[column] = figure_table[column].map(
                lambda value: "NA" if pd.isna(value) else f"{value:.2f}"
            )
        p_columns = [column for column in figure_table.columns if column.endswith(" p")]
        for column in p_columns:
            figure_table[column] = figure_table[column].map(format_p_value)
        figure_table = figure_table.rename(columns={
            "QIF position or contrast": "QIF position\nor contrast",
            "Predictor-only β": "Predictor-only\nβ",
            "Predictor-only p": "Predictor-only\np",
            "Predictor-only adjusted R²": "Predictor-only\nadjusted R²",
            "Full ANCOVA β": "Full ANCOVA\nβ",
            "Full ANCOVA p": "Full ANCOVA\np",
            "Full ANCOVA adjusted R²": "Full ANCOVA\nadjusted R²",
            "Earlier-magnitude p": "Earlier-magnitude\np",
        })

        row_count = max(1, len(figure_table))
        width = 17.5 if characteristic == "Trajectory" else 16.2
        fig, ax = plt.subplots(figsize=(width, 2.2 + 0.48 * row_count))
        ax.axis("off")
        ax.set_title(
            (f"{family_label}: {characteristic} predictors after FDR and "
             "full ANCOVA* adjustment" if require_full_ancova_significance else
             f"{family_label}: {characteristic} FDR-selected predictors with full ANCOVA* sensitivity"),
            fontsize=12, fontweight="bold", pad=2, y=0.92,
        )
        column_count = len(figure_table.columns)
        fixed_widths = [0.19, 0.14, 0.15] + [
            (1 - 0.48) / (column_count - 3)
        ] * (column_count - 3)
        table_artist = ax.table(
            cellText=figure_table.values,
            colLabels=figure_table.columns,
            cellLoc="center", colLoc="center",
            bbox=[0, 0.10, 1, 0.77],
            colWidths=fixed_widths,
        )
        table_artist.auto_set_font_size(False)
        table_artist.set_fontsize(7.8)
        table_artist.scale(1, 1.4)
        r2_values = pd.to_numeric(
            table["Full ANCOVA adjusted R²"], errors="coerce"
        )
        r2_max = max(0.0, r2_values.max(skipna=True))
        r2_column = list(figure_table.columns).index(
            "Full ANCOVA\nadjusted R²"
        )
        green_cmap = plt.get_cmap("Greens")
        for (row, column), cell in table_artist.get_celld().items():
            cell.set_edgecolor("#D0D0D0")
            cell.set_linewidth(0.6)
            if row == 0:
                cell.set_facecolor("#E9EEF3")
                cell.set_text_props(weight="bold")
                cell.set_height(cell.get_height() * 1.35)
            elif column == r2_column:
                value = r2_values.iloc[row - 1]
                scaled = (
                    0.0 if pd.isna(value) or r2_max <= 0
                    else np.clip(value / r2_max, 0, 1)
                )
                cell.set_facecolor(green_cmap(0.12 + 0.55 * scaled))
                cell.set_text_props(weight="bold")
            elif row % 2 == 0:
                cell.set_facecolor("#F7F7F7")
            else:
                cell.set_facecolor("white")
            if column in (0, 1, 2) and row > 0:
                cell.set_text_props(ha="left")

        footnote = (
            "*Full ANCOVA covariates: sex, body mass, and fresh MVDC peak "
            "torque. Full ANCOVA adjusted R² refers to the complete model."
        )
        if characteristic == "Trajectory":
            footnote += (
                " Earlier-magnitude p is a secondary magnitude-bias "
                "sensitivity."
            )
        ax.text(
            0, 0.035, footnote, transform=ax.transAxes,
            ha="left", va="bottom", fontsize=8, color="#444444",
        )
        fig.tight_layout()
        stem = safe_filename(f"{family_label}_{characteristic}_full_ancova")
        png_path = bounded_output_path(output_dir / f"{stem}.png")
        pdf_path = bounded_output_path(output_dir / f"{stem}.pdf")
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        outputs[characteristic] = {
            "png_path": png_path,
            "pdf_path": pdf_path,
        }
    return outputs


def build_emg_torque_preservation_tables(
    *,
    family_results: Mapping[str, Mapping[str, pd.DataFrame]],
    output_dir: str | Path | None = None,
):
    """Combine nominal Step 2.5-2.7 findings into MVDC and MVIC tables."""
    frames = []
    for family_label, results in family_results.items():
        frame = results["screen"].copy()
        frame = frame.loc[frame["unadjusted_p_lt_0_05"].fillna(False)].copy()
        frame["Predictor family"] = family_label
        frames.append(frame)
    if not frames:
        raise ValueError("No Step 2.5-2.7 result families were supplied.")

    combined = pd.concat(frames, ignore_index=True)
    combined["Characteristic"] = np.select(
        [
            combined["summary_type"].astype(str).eq("Trajectory contrast"),
            combined["stream"].astype(str).str.endswith("_drift"),
            combined["stream"].astype(str).str.endswith("_levels"),
        ],
        ["Set-drift escalation", "Set drift", "Set level"],
        default=combined["summary_type"].astype(str),
    )
    combined["QIF position or contrast"] = combined["summary_label"].map(
        format_qif_position
    )
    combined["Predictor"] = combined["variable_clean"].astype(str)
    combined = combined.rename(columns={
        "estimate_emg_only": "Predictor-only β",
        "p_value_emg_only": "Nominal p",
        "fdr_p_emg_only": "FDR p",
        "adj_r_squared_emg_only": "Predictor-only adjusted R²",
        "estimate_final_plus_emg": "Full ANCOVA β",
        "p_value_final_plus_emg": "Full ANCOVA p",
        "fdr_p_complete_ancova": "Full ANCOVA FDR p",
        "adj_r_squared_final_plus_emg": "Full ANCOVA adjusted R²",
        "incremental_adj_r_squared_final_plus_emg": (
            "Incremental adjusted R²"
        ),
        "p_value_earlier_magnitude_plus_emg": "Earlier-magnitude p",
    })
    columns = [
        "Predictor family", "Characteristic", "Predictor",
        "QIF position or contrast", "Predictor-only β", "Nominal p",
        "FDR p", "Predictor-only adjusted R²", "Full ANCOVA β",
        "Full ANCOVA p", "Full ANCOVA adjusted R²",
        "Incremental adjusted R²", "Earlier-magnitude p",
    ]
    tables = {}
    for contraction in ("MVDC", "MVIC"):
        table = combined.loc[
            combined["torque_outcome"].astype(str).str.contains(
                contraction, case=False, na=False
            ),
            columns,
        ].copy()
        table = table.sort_values(
            ["Predictor family", "Characteristic", "FDR p", "Nominal p"],
            kind="stable",
        ).reset_index(drop=True)
        tables[contraction] = table
        if output_dir is not None:
            destination = Path(output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            table.to_csv(
                bounded_output_path(
                    destination / f"step2_5_2_7_{contraction.lower()}_nominal.csv"
                ),
                index=False,
            )
    return tables


def style_emg_torque_preservation_table(
    table: pd.DataFrame,
    *,
    caption: str,
):
    """Style one nominal Step 2.5-2.7 torque-preservation table."""
    p_columns = [column for column in table.columns if column.endswith(" p")]
    beta_columns = ["Predictor-only β", "Full ANCOVA β"]
    r2_columns = [
        "Predictor-only adjusted R²", "Full ANCOVA adjusted R²",
        "Incremental adjusted R²",
    ]
    return (
        table.style
        .format({
            **{column: "{:.2f}" for column in beta_columns + r2_columns},
            **{column: format_p_value for column in p_columns},
        }, na_rep="NA")
        .background_gradient(
            subset=["Incremental adjusted R²"], cmap="Greens"
        )
        .set_properties(subset=p_columns, **{"white-space": "nowrap"})
        .set_caption(caption)
    )


def export_emg_torque_preservation_figures(
    *,
    tables: Mapping[str, pd.DataFrame],
    output_dir: str | Path,
    dpi: int = 400,
    show: bool = True,
):
    """Export separate MVDC and MVIC Step 2.5-2.7 summary figures."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for contraction, table in tables.items():
        if table.empty:
            outputs[contraction] = None
            continue
        figure_table = table.copy()
        numeric_columns = [
            "Predictor-only β", "Predictor-only adjusted R²",
            "Full ANCOVA β", "Full ANCOVA adjusted R²",
            "Incremental adjusted R²",
        ]
        for column in numeric_columns:
            figure_table[column] = figure_table[column].map(
                lambda value: "NA" if pd.isna(value) else f"{value:.2f}"
            )
        p_columns = [column for column in figure_table.columns if column.endswith(" p")]
        for column in p_columns:
            figure_table[column] = figure_table[column].map(format_p_value)
        figure_table = figure_table.rename(columns={
            "Predictor family": "Predictor\nfamily",
            "QIF position or contrast": "QIF position\nor contrast",
            "Predictor-only β": "Predictor-only\nβ",
            "Predictor-only adjusted R²": "Predictor-only\nadjusted R²",
            "Full ANCOVA β": "Full ANCOVA\nβ",
            "Full ANCOVA p": "Full ANCOVA\np",
            "Full ANCOVA adjusted R²": "Full ANCOVA\nadjusted R²",
            "Incremental adjusted R²": "Incremental\nadjusted R²",
            "Earlier-magnitude p": "Earlier-magnitude\np",
        })

        row_count = max(1, len(figure_table))
        fig, ax = plt.subplots(figsize=(20.5, 2.2 + 0.48 * row_count))
        ax.axis("off")
        ax.set_title(
            f"{contraction} whole-QIF peak-torque preservation: "
            "nominal EMG predictors",
            fontsize=12.5, fontweight="bold", pad=1, y=0.915,
        )
        column_count = len(figure_table.columns)
        fixed_widths = [0.065, 0.095, 0.145, 0.13] + [
            (1 - 0.435) / (column_count - 4)
        ] * (column_count - 4)
        artist = ax.table(
            cellText=figure_table.values,
            colLabels=figure_table.columns,
            cellLoc="center", colLoc="center",
            bbox=[0, 0.09, 1, 0.80],
            colWidths=fixed_widths,
        )
        artist.auto_set_font_size(False)
        artist.set_fontsize(8.2)
        artist.scale(1, 1.45)
        incremental = pd.to_numeric(
            table["Incremental adjusted R²"], errors="coerce"
        )
        finite = incremental.dropna()
        low = min(0.0, finite.min()) if not finite.empty else 0.0
        high = finite.max() if not finite.empty else 0.0
        incremental_column = list(figure_table.columns).index(
            "Incremental\nadjusted R²"
        )
        green_cmap = plt.get_cmap("Greens")
        for (row, column), cell in artist.get_celld().items():
            cell.set_edgecolor("#D0D0D0")
            cell.set_linewidth(0.6)
            if row == 0:
                cell.set_facecolor("#E9EEF3")
                cell.set_text_props(weight="bold")
                cell.set_height(cell.get_height() * 1.35)
            elif column == incremental_column:
                value = incremental.iloc[row - 1]
                scaled = (
                    0.0 if pd.isna(value) or high <= low
                    else np.clip((value - low) / (high - low), 0, 1)
                )
                cell.set_facecolor(green_cmap(0.10 + 0.60 * scaled))
                cell.set_text_props(weight="bold")
            elif row % 2 == 0:
                cell.set_facecolor("#F7F7F7")
            else:
                cell.set_facecolor("white")
            if column in (0, 1, 2, 3) and row > 0:
                cell.set_text_props(ha="left")

        ax.text(
            0, 0.040,
            "*Full ANCOVA covariates: sex, body mass, and corresponding "
            "pre-QIF peak torque. Incremental adjusted R² is relative to "
            "the covariate-only model. Earlier-magnitude p is reported only "
            "for escalation predictors.",
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8.5, color="#444444",
        )
        fig.tight_layout()
        stem = f"step2_5_2_7_{contraction.lower()}_emg_summary"
        png_path = bounded_output_path(output_dir / f"{stem}.png")
        pdf_path = bounded_output_path(output_dir / f"{stem}.pdf")
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        outputs[contraction] = {"png_path": png_path, "pdf_path": pdf_path}
    return outputs


def _stacked_nmf_key(row: pd.Series, model_name: str) -> tuple:
    """Return the in-memory fitted-model key for a stacked NMF result."""
    if "contrast" in row.index:
        return (row["contrast"], row["nmf_feature"], model_name)
    return (row["nmf_feature"], model_name)


def _stacked_nmf_prediction_frame(fitted, grid: pd.DataFrame) -> pd.DataFrame:
    """Return fixed-effect predictions and 95% CIs for a MixedLM grid."""
    from patsy import build_design_matrices

    design = build_design_matrices(
        [fitted.model.data.design_info], grid, return_type="dataframe"
    )[0]
    fixed_names = list(fitted.fe_params.index)
    design = design.loc[:, fixed_names]
    beta = fitted.fe_params.loc[fixed_names].to_numpy(dtype=float)
    covariance = fitted.cov_params().loc[fixed_names, fixed_names].to_numpy(
        dtype=float
    )
    matrix = design.to_numpy(dtype=float)
    estimate = matrix @ beta
    variance = np.einsum("ij,jk,ik->i", matrix, covariance, matrix)
    se = np.sqrt(np.clip(variance, 0.0, None))
    result = grid.copy()
    result["estimate"] = estimate
    result["ci_low"] = estimate - 1.96 * se
    result["ci_high"] = estimate + 1.96 * se
    return result


def plot_stacked_nmf_interactions(
    *,
    analysis: pd.DataFrame,
    summary: pd.DataFrame,
    fitted_models: Mapping,
    output_dir: str | Path,
    model_name: str,
    outcome_scope: str,
    file_prefix: str,
    show: bool = True,
    dpi: int = 400,
) -> list[Path]:
    """Plot adjusted MVDC-versus-MVIC NMF interactions as separate figures."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = summary.loc[summary["model_name"].eq(model_name)].copy()
    paths = []
    # Force-mode colors are deliberately distinct from the notebook's
    # blue/pink Male/Female palette.
    force_colors = {"MVDC": "#00897B", "MVIC": "#E69F00"}

    for _, row in selected.iterrows():
        mask = analysis["nmf_feature"].eq(row["nmf_feature"])
        if "contrast" in analysis.columns:
            mask &= analysis["contrast"].eq(row["contrast"])
        data = analysis.loc[mask].copy()
        fitted = fitted_models.get(_stacked_nmf_key(row, model_name))
        if fitted is None:
            # Step 4A has one contrast and uses the compact two-part key;
            # Step 4B retains contrast in its three-part fitted-model key.
            fitted = fitted_models.get((row["nmf_feature"], model_name))
        if fitted is None or data.empty:
            continue

        x_values = np.linspace(
            data["nmf_change_z"].min(), data["nmf_change_z"].max(), 120
        )
        grids = []
        for force_type in ["MVDC", "MVIC"]:
            grid = pd.DataFrame({
                "nmf_change_z": x_values,
                "force_type": force_type,
                "sex": "M",
            })
            for column in [
                "fresh_torque_z",
                "second_last_torque_z",
                "nmf_start_z",
                "body_mass_z",
            ]:
                if column in data.columns:
                    grid[column] = 0.0
            grids.append(_stacked_nmf_prediction_frame(fitted, grid))

        fig, ax = plt.subplots(figsize=(7.2, 5.4))
        for force_type in ["MVDC", "MVIC"]:
            observed = data.loc[data["force_type"].eq(force_type)]
            ax.scatter(
                observed["nmf_change_z"], observed["outcome_z"],
                s=30, alpha=0.72, color=force_colors[force_type],
                edgecolor="white", linewidth=0.5, label=force_type,
            )
            prediction = next(
                item for item in grids
                if item["force_type"].iloc[0] == force_type
            )
            ax.plot(
                prediction["nmf_change_z"], prediction["estimate"],
                color=force_colors[force_type], linewidth=2.1,
            )
            ax.fill_between(
                prediction["nmf_change_z"].to_numpy(dtype=float),
                prediction["ci_low"].to_numpy(dtype=float),
                prediction["ci_high"].to_numpy(dtype=float),
                color=force_colors[force_type], alpha=0.14, linewidth=0,
            )

        contrast_label = format_qif_position(row["contrast"])
        ax.set_title(
            f"{outcome_scope} peak-torque change ~ {row['nmf_label']}\n"
            f"{contrast_label}\nCovariate-adjusted associations",
            fontsize=12, pad=9,
        )
        ax.set_xlabel(
            f"{row['nmf_label']} ({contrast_label}; standardized)"
        )
        ax.set_ylabel(f"{outcome_scope} peak-torque change (standardized)")
        ax.axhline(0, color="#555555", linewidth=0.8, alpha=0.25, zorder=0)
        ax.grid(alpha=0.16)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.01),
                  ncol=2)
        annotation = (
            f"Adjusted MVDC beta={row['mvdc_nmf_estimate']:.2f}; nominal "
            f"{format_p_value(row['mvdc_nmf_p_value'])}\n"
            f"Adjusted MVIC beta={row['mvic_nmf_estimate']:.2f}; nominal "
            f"{format_p_value(row['mvic_nmf_p_value'])}\n"
            f"Adjusted slope difference (MVIC - MVDC)={row['mvic_minus_mvdc_estimate']:.2f}; "
            f"{format_p_value(row['mvic_minus_mvdc_p_value'])}\n"
            f"Interaction BH-FDR "
            f"{format_significance_level(row['mvic_minus_mvdc_fdr_p'], prefix='p')}"
        )
        ax.text(
            0.98, 0.04, annotation, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8.7,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white",
                  "edgecolor": "#CCCCCC", "alpha": 0.92},
        )
        fig.text(
            0.5, 0.01,
            "Lines: adjusted predictions at mean covariates, male reference.\n"
            "Points: unadjusted standardized observations; shading: 95% CI.",
            ha="center", va="bottom", fontsize=8,
        )
        fig.tight_layout(rect=(0, 0.075, 1, 1))
        stem = safe_filename(
            f"{file_prefix}_{row['contrast']}_{row['nmf_label']}_interaction"
        )
        path = bounded_output_path(output_dir / f"{stem}.png")
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        paths.append(path)
    return paths


def plot_stacked_nmf_forests(
    *,
    summary: pd.DataFrame,
    output_dir: str | Path,
    model_name: str,
    outcome_scope: str,
    file_prefix: str,
    show: bool = True,
    dpi: int = 400,
) -> dict[str, list[Path]]:
    """Export separate paired-slope and direct-interaction forest plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = summary.loc[summary["model_name"].eq(model_name)].copy()
    outputs = {"slope_forests": [], "interaction_forests": []}
    force_colors = {"MVDC": "#00897B", "MVIC": "#E69F00"}

    for contrast, block in selected.groupby("contrast", observed=True):
        block = block.sort_values("mvic_minus_mvdc_estimate").reset_index(drop=True)
        y = np.arange(len(block), dtype=float)
        fig, ax = plt.subplots(figsize=(8.2, 4.4 + 0.3 * len(block)))
        for force_type, offset in [("MVDC", -0.11), ("MVIC", 0.11)]:
            prefix = force_type.lower()
            estimates = block[f"{prefix}_nmf_estimate"].to_numpy(dtype=float)
            low = block[f"{prefix}_nmf_ci_low"].to_numpy(dtype=float)
            high = block[f"{prefix}_nmf_ci_high"].to_numpy(dtype=float)
            ax.errorbar(
                estimates, y + offset,
                xerr=np.vstack([estimates - low, high - estimates]),
                fmt="o", color=force_colors[force_type], capsize=3,
                linewidth=1.4, markersize=6, label=force_type,
            )
        ax.axvline(0, color="#555555", linestyle="--", linewidth=1,
                   alpha=0.22, zorder=0)
        ax.set_yticks(y, block["nmf_label"])
        ax.set_xlabel("Covariate-adjusted standardized NMF-change slope [95% CI]")
        ax.set_title(
            f"{outcome_scope} peak-torque change: adjusted NMF slopes\n"
            f"{format_qif_position(contrast)}",
            fontsize=12, pad=8,
        )
        ax.legend(frameon=False, loc="lower right")
        ax.grid(axis="x", alpha=0.16)
        fig.tight_layout()
        path = bounded_output_path(
            output_dir / f"{safe_filename(file_prefix + '_' + contrast)}_slopes.png"
        )
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        outputs["slope_forests"].append(path)

        fig, ax = plt.subplots(figsize=(8.2, 4.4 + 0.3 * len(block)))
        estimates = block["mvic_minus_mvdc_estimate"].to_numpy(dtype=float)
        low = block["mvic_minus_mvdc_ci_low"].to_numpy(dtype=float)
        high = block["mvic_minus_mvdc_ci_high"].to_numpy(dtype=float)
        ax.errorbar(
            estimates, y,
            xerr=np.vstack([estimates - low, high - estimates]),
            fmt="o", color="#7A5195", capsize=3, linewidth=1.5, markersize=6,
        )
        ax.axvline(0, color="#555555", linestyle="--", linewidth=1,
                   alpha=0.22, zorder=0)
        ax.set_yticks(y, block["nmf_label"])
        ax.set_xlabel("Covariate-adjusted slope difference: MVIC - MVDC [95% CI]")
        ax.set_title(
            f"{outcome_scope} peak-torque change: covariate-adjusted slope difference\n"
            f"{format_qif_position(contrast)}",
            fontsize=12, pad=8,
        )
        ax.grid(axis="x", alpha=0.16)
        x_range = ax.get_xlim()[1] - ax.get_xlim()[0]
        for index, row in block.iterrows():
            label = (
                f"{format_p_value(row['mvic_minus_mvdc_p_value'])}; "
                f"Interaction BH-FDR {format_significance_level(row['mvic_minus_mvdc_fdr_p'])}"
            )
            ax.text(
                row["mvic_minus_mvdc_ci_high"] + 0.025 * x_range,
                index, label, va="center", fontsize=8.4,
            )
        fig.tight_layout()
        path = bounded_output_path(
            output_dir
            / f"{safe_filename(file_prefix + '_' + contrast)}_slope_difference.png"
        )
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        outputs["interaction_forests"].append(path)
    return outputs


def export_stacked_nmf_sensitivity_tables(
    *,
    summary: pd.DataFrame,
    output_dir: str | Path,
    model_name: str,
    outcome_scope: str,
    file_prefix: str,
    covariate_note: str,
    show: bool = True,
    dpi: int = 400,
) -> dict[str, object]:
    """Save complete sensitivity data and compact full-model table figures."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hierarchy_path = output_dir / f"{file_prefix}_complete_hierarchy.csv"
    summary.to_csv(hierarchy_path, index=False)
    outputs = {"hierarchy_csv": hierarchy_path, "tables": {}}
    selected = summary.loc[summary["model_name"].eq(model_name)].copy()
    for contrast, block in selected.groupby("contrast", observed=True):
        block = block.sort_values("mvic_minus_mvdc_p_value").reset_index(drop=True)
        table = pd.DataFrame({
            "NMF predictor": block["nmf_label"],
            "MVDC beta": block["mvdc_nmf_estimate"],
            "MVDC p": block["mvdc_nmf_p_value"],
            "MVIC beta": block["mvic_nmf_estimate"],
            "MVIC p": block["mvic_nmf_p_value"],
            "MVIC - MVDC beta": block["mvic_minus_mvdc_estimate"],
            "Difference CI low": block["mvic_minus_mvdc_ci_low"],
            "Difference CI high": block["mvic_minus_mvdc_ci_high"],
            "Interaction p": block["mvic_minus_mvdc_p_value"],
            "Interaction FDR p": block["mvic_minus_mvdc_fdr_p"],
            "Random-intercept ICC": block["random_intercept_icc"],
            "Singular fit": block["singular_fit"],
        })
        stem = safe_filename(f"{file_prefix}_{contrast}_full_model")
        csv_path = output_dir / f"{stem}.csv"
        table.to_csv(csv_path, index=False)
        display_table = pd.DataFrame({
            "NMF predictor": table["NMF predictor"],
            "Adjusted MVDC β\n(nominal p)": [
                f"{beta:.2f} ({format_p_value(p_value)})"
                for beta, p_value in zip(table["MVDC beta"], table["MVDC p"])
            ],
            "Adjusted MVIC β\n(nominal p)": [
                f"{beta:.2f} ({format_p_value(p_value)})"
                for beta, p_value in zip(table["MVIC beta"], table["MVIC p"])
            ],
            "Adjusted slope difference\nMVIC − MVDC β [95% CI]": [
                f"{beta:.2f} [{low:.2f}, {high:.2f}]"
                for beta, low, high in zip(
                    table["MVIC - MVDC beta"],
                    table["Difference CI low"],
                    table["Difference CI high"],
                )
            ],
            "Interaction p": table["Interaction p"].map(format_p_value),
            "Interaction\nBH-FDR p": table["Interaction FDR p"].map(
                format_p_value
            ),
            "Random\nICC": table["Random-intercept ICC"].map(
                lambda value: "NA" if pd.isna(value) else f"{value:.2f}"
            ),
            "Singular\nfit": table["Singular fit"].map(
                lambda value: "Yes" if bool(value) else "No"
            ),
        })

        fig, ax = plt.subplots(figsize=(15.2, 3.5 + 0.48 * len(table)))
        ax.axis("off")
        ax.set_title(
            f"{outcome_scope} peak-torque change: adjusted NMF slope comparison\n"
            f"{format_qif_position(contrast)}",
            fontsize=12.5, fontweight="bold", pad=2, y=0.91,
        )
        widths = [0.19, 0.13, 0.13, 0.23, 0.10, 0.11, 0.07, 0.07]
        artist = ax.table(
            cellText=display_table.values,
            colLabels=display_table.columns,
            cellLoc="center", colLoc="center",
            bbox=[0, 0.22, 1, 0.64], colWidths=widths,
        )
        artist.auto_set_font_size(False)
        artist.set_fontsize(9.1)
        artist.scale(1, 1.46)
        fdr_column = list(display_table.columns).index("Interaction\nBH-FDR p")
        interaction_fdr = pd.to_numeric(
            table["Interaction FDR p"], errors="coerce"
        )
        for (row, column), cell in artist.get_celld().items():
            cell.set_edgecolor("#D0D0D0")
            cell.set_linewidth(0.6)
            if row == 0:
                cell.set_facecolor("#E9EEF3")
                cell.set_text_props(weight="bold")
                cell.set_height(cell.get_height() * 1.30)
            elif column == fdr_column:
                p_value = interaction_fdr.iloc[row - 1]
                if pd.notna(p_value) and p_value < 0.05:
                    cell.set_facecolor("#A8DDB5")
                    cell.set_text_props(weight="bold")
                else:
                    cell.set_facecolor("#EAF4EC")
            elif row % 2 == 0:
                cell.set_facecolor("#F7F7F7")
            else:
                cell.set_facecolor("white")
            if column == 0 and row > 0:
                cell.set_text_props(ha="left")
        ax.text(
            0, 0.145,
            f"{covariate_note}\nRandom ICC quantifies participant-level "
            "residual clustering; singular fit indicates collapse of the "
            "random-intercept variance.",
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8.5, color="#444444", linespacing=1.35,
        )
        fig.tight_layout()
        png_path = output_dir / f"{stem}.png"
        pdf_path = output_dir / f"{stem}.pdf"
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        outputs["tables"][contrast] = {
            "table": table,
            "csv_path": csv_path,
            "png_path": png_path,
            "pdf_path": pdf_path,
        }
    return outputs


def plot_stacked_mwave_interactions(
    *,
    analysis: pd.DataFrame,
    summary: pd.DataFrame,
    fitted_models: Mapping,
    output_dir: str | Path,
    model_name: str = "full_starting_state_plus_predictor",
    show: bool = True,
    dpi: int = 400,
) -> list[Path]:
    """Plot adjusted MVDC-versus-MVIC terminal M-wave interactions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = summary.loc[summary["model_name"].eq(model_name)].copy()
    force_colors = {"MVDC": "#00897B", "MVIC": "#E69F00"}
    paths = []

    for _, row in selected.iterrows():
        contrast = row["contrast"]
        data = analysis.loc[analysis["contrast"].eq(contrast)].copy()
        fitted = fitted_models.get((contrast, model_name))
        if fitted is None or data.empty:
            continue
        x_values = np.linspace(
            data["mwave_change_z"].min(),
            data["mwave_change_z"].max(),
            120,
        )
        predictions = {}
        for force_type in ["MVDC", "MVIC"]:
            grid = pd.DataFrame({
                "mwave_change_z": x_values,
                "force_type": force_type,
                "sex": "M",
                "fresh_torque_z": 0.0,
                "second_last_torque_z": 0.0,
                "mwave_start_z": 0.0,
            })
            predictions[force_type] = _stacked_nmf_prediction_frame(
                fitted, grid
            )

        fig, ax = plt.subplots(figsize=(7.3, 5.5))
        for force_type in ["MVDC", "MVIC"]:
            observed = data.loc[data["force_type"].eq(force_type)]
            ax.scatter(
                observed["mwave_change_z"], observed["outcome_z"],
                s=31, alpha=0.72, color=force_colors[force_type],
                edgecolor="white", linewidth=0.5, label=force_type,
            )
            prediction = predictions[force_type]
            ax.plot(
                prediction["mwave_change_z"], prediction["estimate"],
                color=force_colors[force_type], linewidth=2.1,
            )
            ax.fill_between(
                prediction["mwave_change_z"].to_numpy(dtype=float),
                prediction["ci_low"].to_numpy(dtype=float),
                prediction["ci_high"].to_numpy(dtype=float),
                color=force_colors[force_type], alpha=0.14, linewidth=0,
            )

        contrast_label = format_qif_position(contrast)
        ax.set_title(
            "Terminal peak-torque change ~ Proximal First Phase "
            f"M-wave amplitude change\n{contrast_label}",
            fontsize=12, pad=9,
        )
        ax.set_xlabel(
            f"Proximal First Phase M-wave amplitude change "
            f"({contrast_label}; standardized)"
        )
        ax.set_ylabel("Terminal peak-torque change (standardized)")
        ax.axhline(0, color="#555555", linewidth=0.8, alpha=0.25, zorder=0)
        ax.grid(alpha=0.16)
        ax.legend(
            frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.01),
            ncol=2,
        )
        annotation = (
            f"MVDC β={row['mvdc_mwave_estimate']:.2f}; "
            f"{format_p_value(row['mvdc_mwave_p_value'])}\n"
            f"MVIC β={row['mvic_mwave_estimate']:.2f}; "
            f"{format_p_value(row['mvic_mwave_p_value'])}\n"
            f"MVIC − MVDC β={row['mvic_minus_mvdc_estimate']:.2f}; "
            f"{format_p_value(row['mvic_minus_mvdc_p_value'])}\n"
            f"interaction FDR "
            f"{format_significance_level(row['mvic_minus_mvdc_fdr_p'], prefix='p')}"
        )
        ax.text(
            0.98, 0.04, annotation, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8.7,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white",
                  "edgecolor": "#CCCCCC", "alpha": 0.92},
        )
        fig.tight_layout()
        path = bounded_output_path(
            output_dir
            / f"{safe_filename('step6_' + contrast)}_interaction.png"
        )
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        paths.append(path)
    return paths


def plot_stacked_mwave_sensitivity_forests(
    *,
    summary: pd.DataFrame,
    output_dir: str | Path,
    model_order: Sequence[str],
    model_labels: Mapping[str, str] | None = None,
    show: bool = True,
    dpi: int = 400,
) -> dict[str, list[Path]]:
    """Plot paired force-mode slopes and interactions across adjustment stages."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_labels = model_labels or {}
    force_colors = {"MVDC": "#00897B", "MVIC": "#E69F00"}
    outputs = {"slope_forests": [], "interaction_forests": []}

    for contrast, contrast_data in summary.groupby("contrast", observed=True):
        ordered = []
        for model_name in model_order:
            match = contrast_data.loc[
                contrast_data["model_name"].eq(model_name)
            ]
            if not match.empty:
                ordered.append(match.iloc[0])
        if not ordered:
            continue
        block = pd.DataFrame(ordered).reset_index(drop=True)
        block["display_model"] = block["model_name"].map(
            lambda value: model_labels.get(value, value)
        )
        y = np.arange(len(block))[::-1]
        contrast_label = format_qif_position(contrast)

        fig, ax = plt.subplots(figsize=(9.0, 4.8 + 0.32 * len(block)))
        for force_type, offset in [("MVDC", -0.11), ("MVIC", 0.11)]:
            prefix = force_type.lower()
            estimates = block[f"{prefix}_mwave_estimate"].to_numpy(float)
            low = block[f"{prefix}_mwave_ci_low"].to_numpy(float)
            high = block[f"{prefix}_mwave_ci_high"].to_numpy(float)
            ax.errorbar(
                estimates, y + offset,
                xerr=np.vstack([estimates - low, high - estimates]),
                fmt="o", color=force_colors[force_type], capsize=3,
                linewidth=1.4, markersize=6, label=force_type,
            )
        ax.axvline(
            0, color="#555555", linestyle="--", linewidth=1,
            alpha=0.22, zorder=0,
        )
        ax.set_yticks(y, block["display_model"])
        ax.set_xlabel("Standardized M-wave-change slope [95% CI]")
        ax.set_title(
            "Terminal peak-torque change: M-wave slopes by force mode\n"
            f"{contrast_label}",
            fontsize=12, pad=8,
        )
        ax.legend(frameon=False, loc="lower right")
        ax.grid(axis="x", alpha=0.16)
        fig.tight_layout()
        path = bounded_output_path(
            output_dir
            / f"{safe_filename('step6_' + contrast)}_paired_slopes.png"
        )
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        outputs["slope_forests"].append(path)

        fig, ax = plt.subplots(figsize=(9.0, 4.8 + 0.32 * len(block)))
        estimates = block["mvic_minus_mvdc_estimate"].to_numpy(float)
        low = block["mvic_minus_mvdc_ci_low"].to_numpy(float)
        high = block["mvic_minus_mvdc_ci_high"].to_numpy(float)
        ax.errorbar(
            estimates, y,
            xerr=np.vstack([estimates - low, high - estimates]),
            fmt="o", color="#7A5195", capsize=3, linewidth=1.5,
            markersize=6,
        )
        ax.axvline(
            0, color="#555555", linestyle="--", linewidth=1,
            alpha=0.22, zorder=0,
        )
        ax.set_yticks(y, block["display_model"])
        ax.set_xlabel("MVIC − MVDC standardized M-wave slope [95% CI]")
        ax.set_title(
            "Terminal peak-torque change: formal force-mode interaction\n"
            f"{contrast_label}",
            fontsize=12, pad=8,
        )
        ax.grid(axis="x", alpha=0.16)
        x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
        for position, (_, item) in zip(y, block.iterrows()):
            ax.text(
                item["mvic_minus_mvdc_ci_high"] + 0.025 * x_span,
                position,
                f"{format_p_value(item['mvic_minus_mvdc_p_value'])}; "
                f"FDR {format_significance_level(item['mvic_minus_mvdc_fdr_p'])}",
                va="center", fontsize=8.4,
            )
        fig.tight_layout()
        path = bounded_output_path(
            output_dir
            / f"{safe_filename('step6_' + contrast)}_interaction_forest.png"
        )
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        outputs["interaction_forests"].append(path)
    return outputs


def export_stacked_mwave_sensitivity_tables(
    *,
    summary: pd.DataFrame,
    output_dir: str | Path,
    model_order: Sequence[str],
    model_labels: Mapping[str, str] | None = None,
    covariate_note: str,
    show: bool = True,
    dpi: int = 400,
) -> dict[str, object]:
    """Export Step 6 mixed-model sensitivity hierarchies as tables."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_labels = model_labels or {}
    hierarchy_path = bounded_output_path(
        output_dir / "step6_complete_mwave_slope_hierarchy.csv"
    )
    summary.to_csv(hierarchy_path, index=False)
    outputs = {"hierarchy_csv": hierarchy_path, "tables": {}}
    compact_model_labels = {
        "predictor_only": "M-wave change only",
        "sex_plus_predictor": "+ Sex",
        "fresh_strength_plus_predictor": "+ Fresh torque",
        "residual_capacity_plus_predictor": "+ Second Last torque",
        "both_force_states_plus_predictor": "+ Both force states",
        "full_starting_state_plus_predictor": "+ Starting M-wave amplitude",
    }

    for contrast, contrast_data in summary.groupby("contrast", observed=True):
        rows = []
        for model_name in model_order:
            match = contrast_data.loc[
                contrast_data["model_name"].eq(model_name)
            ]
            if match.empty:
                continue
            row = match.iloc[0]
            rows.append({
                "Model": compact_model_labels.get(
                    model_name,
                    model_labels.get(model_name, row.get("model_label", model_name)),
                ),
                "MVDC beta": row["mvdc_mwave_estimate"],
                "MVDC p": row["mvdc_mwave_p_value"],
                "MVIC beta": row["mvic_mwave_estimate"],
                "MVIC p": row["mvic_mwave_p_value"],
                "MVIC - MVDC beta": row["mvic_minus_mvdc_estimate"],
                "Difference CI low": row["mvic_minus_mvdc_ci_low"],
                "Difference CI high": row["mvic_minus_mvdc_ci_high"],
                "Interaction p": row["mvic_minus_mvdc_p_value"],
                "Interaction FDR p": row["mvic_minus_mvdc_fdr_p"],
                "Random-intercept ICC": row["random_intercept_icc"],
                "Singular fit": row["singular_fit"],
            })
        table = pd.DataFrame(rows)
        stem = safe_filename(f"step6_{contrast}_sensitivity")
        csv_path = bounded_output_path(output_dir / f"{stem}.csv")
        table.to_csv(csv_path, index=False)

        display_table = pd.DataFrame({
            "Adjustment stage": table["Model"],
            "MVDC β (p)": [
                f"{beta:.2f} ({format_p_value(p_value)})"
                for beta, p_value in zip(table["MVDC beta"], table["MVDC p"])
            ],
            "MVIC β (p)": [
                f"{beta:.2f} ({format_p_value(p_value)})"
                for beta, p_value in zip(table["MVIC beta"], table["MVIC p"])
            ],
            "MVIC − MVDC β [95% CI]": [
                f"{beta:.2f} [{low:.2f}, {high:.2f}]"
                for beta, low, high in zip(
                    table["MVIC - MVDC beta"],
                    table["Difference CI low"],
                    table["Difference CI high"],
                )
            ],
            "Interaction p": table["Interaction p"].map(format_p_value),
            "Interaction FDR p": table["Interaction FDR p"].map(
                format_p_value
            ),
            "Random-intercept ICC": table["Random-intercept ICC"].map(
                lambda value: "NA" if pd.isna(value) else f"{value:.2f}"
            ),
            "Singular fit": table["Singular fit"].map(
                lambda value: "Yes" if bool(value) else "No"
            ),
        }).rename(columns={
            "Interaction FDR p": "Interaction\nFDR p",
            "Random-intercept ICC": "Random\nICC",
            "Singular fit": "Singular\nfit",
        })

        fig, ax = plt.subplots(figsize=(15.2, 3.6 + 0.50 * len(table)))
        ax.axis("off")
        ax.set_title(
            "Terminal M-wave slope-comparison sensitivity hierarchy\n"
            f"{format_qif_position(contrast)}",
            fontsize=12.5, fontweight="bold", pad=2, y=0.92,
        )
        widths = [0.20, 0.13, 0.13, 0.22, 0.10, 0.11, 0.08, 0.07]
        artist = ax.table(
            cellText=display_table.values,
            colLabels=display_table.columns,
            cellLoc="center", colLoc="center",
            bbox=[0, 0.22, 1, 0.64], colWidths=widths,
        )
        artist.auto_set_font_size(False)
        artist.set_fontsize(9.1)
        artist.scale(1, 1.46)
        interaction_column = list(display_table.columns).index(
            "Interaction\nFDR p"
        )
        interaction_fdr = pd.to_numeric(
            table["Interaction FDR p"], errors="coerce"
        )
        for (row_index, column_index), cell in artist.get_celld().items():
            cell.set_edgecolor("#D0D0D0")
            cell.set_linewidth(0.6)
            if row_index == 0:
                cell.set_facecolor("#E9EEF3")
                cell.set_text_props(weight="bold")
                cell.set_height(cell.get_height() * 1.30)
            elif column_index == interaction_column:
                p_value = interaction_fdr.iloc[row_index - 1]
                if pd.notna(p_value) and p_value < 0.05:
                    cell.set_facecolor("#A8DDB5")
                    cell.set_text_props(weight="bold")
                else:
                    cell.set_facecolor("#EAF4EC")
            elif row_index % 2 == 0:
                cell.set_facecolor("#F7F7F7")
            else:
                cell.set_facecolor("white")
            if column_index == 0 and row_index > 0:
                cell.set_text_props(ha="left")
        ax.text(
            0, 0.145,
            "*Models add covariates sequentially: sex; corresponding pre-QIF "
            "torque; corresponding Second Last torque; both force states; "
            "then starting M-wave amplitude.\nForce-type interactions permit "
            "covariate effects to differ between MVDC and MVIC. FDR correction "
            "is applied across the two M-wave contrasts within each stage.",
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8.5, color="#444444", linespacing=1.35,
        )
        fig.tight_layout()
        png_path = bounded_output_path(output_dir / f"{stem}.png")
        pdf_path = bounded_output_path(output_dir / f"{stem}.pdf")
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        outputs["tables"][contrast] = {
            "table": table,
            "csv_path": csv_path,
            "png_path": png_path,
            "pdf_path": pdf_path,
        }
    return outputs


def export_mwave_sensitivity_tables(
    *,
    results: Mapping[str, pd.DataFrame],
    output_dir: str | Path,
    outcome_column: str,
    outcome_labels: Mapping[str, str],
    final_model: str,
    starting_model: str,
    title_prefix: str,
    covariate_note: str,
    show: bool = True,
    dpi: int = 400,
) -> dict[str, dict[str, object]]:
    """Export one compact M-wave sensitivity table per outcome."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = results["summary"].copy()
    outputs = {}

    for outcome, block in summary.groupby(outcome_column, observed=True):
        block = block.sort_values(
            ["signal_priority", "contrast"], kind="stable"
        ).reset_index(drop=True)
        table = pd.DataFrame({
            "Signal": block["signal_label"],
            "Priority": block["signal_priority"],
            "Contrast": block["contrast"].map(format_qif_position),
            "Predictor beta": block["estimate_predictor_only"],
            "Predictor p": block["p_value_predictor_only"],
            "Predictor FDR p": block["fdr_p_predictor_only"],
            "Full ANCOVA beta": block[f"estimate_{final_model}"],
            "Full ANCOVA p": block[f"p_value_{final_model}"],
            "Full ANCOVA FDR p": block["fdr_p_complete_ancova"],
            "Full ANCOVA adjusted R2": block[f"adj_r_squared_{final_model}"],
            "Incremental adjusted R2": block[
                f"incremental_adj_r_squared_{final_model}"
            ],
            "Starting-magnitude p": block[f"p_value_{starting_model}"],
            "Starting-magnitude FDR p": block[
                "fdr_p_starting_sensitivity"
            ],
        })
        stem = safe_filename(f"{title_prefix}_{outcome}_mwave_sensitivity")
        csv_path = bounded_output_path(output_dir / f"{stem}.csv")
        table.to_csv(csv_path, index=False)

        display_table = table.copy()
        for column in [
            "Predictor beta", "Full ANCOVA beta",
            "Full ANCOVA adjusted R2", "Incremental adjusted R2",
        ]:
            display_table[column] = display_table[column].map(
                lambda value: "NA" if pd.isna(value) else f"{value:.2f}"
            )
        for column in [
            "Predictor p", "Predictor FDR p", "Full ANCOVA p",
            "Full ANCOVA FDR p", "Starting-magnitude p",
            "Starting-magnitude FDR p",
        ]:
            display_table[column] = display_table[column].map(format_p_value)
        display_table = display_table.rename(columns={
            "Predictor beta": "Predictor\nbeta",
            "Predictor p": "Predictor\np",
            "Predictor FDR p": "Predictor\nFDR p",
            "Full ANCOVA beta": "Full ANCOVA\nbeta",
            "Full ANCOVA p": "Full ANCOVA\np",
            "Full ANCOVA FDR p": "Full ANCOVA\nFDR p",
            "Full ANCOVA adjusted R2": "Full ANCOVA\nadjusted R2",
            "Incremental adjusted R2": "Incremental\nadjusted R2",
            "Starting-magnitude p": "Starting-magnitude\np",
            "Starting-magnitude FDR p": "Starting-magnitude\nFDR p",
        })

        fig, ax = plt.subplots(figsize=(20.5, 3.0 + 0.48 * len(table)))
        ax.axis("off")
        outcome_label = outcome_labels.get(outcome, str(outcome))
        ax.set_title(
            f"{title_prefix}: {outcome_label}",
            fontsize=12.5, fontweight="bold", pad=2, y=0.92,
        )
        widths = [0.14, 0.06, 0.12] + [0.068] * 10
        artist = ax.table(
            cellText=display_table.values,
            colLabels=display_table.columns,
            cellLoc="center", colLoc="center",
            bbox=[0, 0.15, 1, 0.72], colWidths=widths,
        )
        artist.auto_set_font_size(False)
        artist.set_fontsize(8.5)
        artist.scale(1, 1.42)
        incremental = pd.to_numeric(
            table["Incremental adjusted R2"], errors="coerce"
        )
        finite = incremental.dropna()
        low = min(0.0, finite.min()) if not finite.empty else 0.0
        high = finite.max() if not finite.empty else 0.0
        incremental_column = list(display_table.columns).index(
            "Incremental\nadjusted R2"
        )
        green_cmap = plt.get_cmap("Greens")
        for (row, column), cell in artist.get_celld().items():
            cell.set_edgecolor("#D0D0D0")
            cell.set_linewidth(0.6)
            if row == 0:
                cell.set_facecolor("#E9EEF3")
                cell.set_text_props(weight="bold")
                cell.set_height(cell.get_height() * 1.32)
            elif column == incremental_column:
                value = incremental.iloc[row - 1]
                scaled = (
                    0.0 if pd.isna(value) or high <= low
                    else np.clip((value - low) / (high - low), 0, 1)
                )
                cell.set_facecolor(green_cmap(0.10 + 0.60 * scaled))
                cell.set_text_props(weight="bold")
            elif row % 2 == 0:
                cell.set_facecolor("#F7F7F7")
            else:
                cell.set_facecolor("white")
            if column in (0, 1, 2) and row > 0:
                cell.set_text_props(ha="left")
        ax.text(
            0, 0.085, covariate_note, transform=ax.transAxes,
            ha="left", va="bottom", fontsize=8.7, color="#444444",
        )
        fig.tight_layout()
        png_path = bounded_output_path(output_dir / f"{stem}.png")
        pdf_path = bounded_output_path(output_dir / f"{stem}.pdf")
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        outputs[str(outcome)] = {
            "table": table,
            "csv_path": csv_path,
            "png_path": png_path,
            "pdf_path": pdf_path,
        }
    return outputs


def plot_mwave_terminal_panels(
    *,
    results: Mapping[str, pd.DataFrame],
    selections: Sequence[Mapping[str, str]],
    output_dir: str | Path,
    outcome_labels: Mapping[str, str],
    show: bool = True,
    dpi: int = 400,
) -> list[Path]:
    """Plot OLS and the Step 5C complete ANCOVA, without recomputing FDR."""
    output_dir = Path(output_dir)
    analysis = results["analysis"]
    summary = results["summary"]
    stage = "both_force_states_plus_predictor"
    paths = []
    for selection in selections:
        mask = pd.Series(True, index=summary.index)
        data_mask = pd.Series(True, index=analysis.index)
        for column, value in selection.items():
            mask &= summary[column].astype(str).eq(str(value))
            data_mask &= analysis[column].astype(str).eq(str(value))
        if mask.sum() != 1:
            raise ValueError(
                f"Expected one Step 5C summary row for {selection}; "
                f"found {int(mask.sum())}."
            )
        row = summary.loc[mask].iloc[0]
        # The audit holds the sample constant, including the extra sensitivity covariate.
        data = analysis.loc[data_mask].dropna(subset=[
            "mwave_change", "outcome_value", "sex", "fresh_torque",
            "second_last_torque", "starting_magnitude",
        ]).copy()
        contrast_label = format_qif_position(row["contrast"])
        outcome_label = outcome_labels.get(row["torque_outcome"], row["torque_outcome"])
        stem = safe_filename(
            f"step5c_{row['torque_outcome']}_{row['signal']}_{row['contrast']}"
        )
        paths.append(plot_ols_sex_ancova_panel(
            data,
            x_col="mwave_change", y_col="outcome_value",
            x_label=f"{row['signal_label']} change ({row['unit']})",
            qif_position=row["contrast"],
            y_label=f"{outcome_label} (Nm)",
            title=f"{outcome_label} ~ {row['signal_label']} change\n{contrast_label}",
            predictor_name="M-wave predictor",
            fdr_p=row["fdr_p_predictor_only"],
            complete_covariates=["fresh_torque", "second_last_torque"],
            complete_fdr_p=row["fdr_p_complete_ancova"],
            expected_complete={key: row[f"{key}_{stage}"]
                               for key in ["estimate", "p_value", "adj_r_squared", "n"]},
            output_path=output_dir / f"{stem}.png",
            show=show, dpi=dpi,
        ))
    return paths


def plot_mwave_sensitivity_forests(
    *,
    results: Mapping[str, pd.DataFrame],
    selections: Sequence[Mapping[str, str]],
    output_dir: str | Path,
    outcome_labels: Mapping[str, str],
    model_order: Sequence[tuple[str, str]],
    show: bool = True,
    dpi: int = 400,
) -> list[Path]:
    """Plot one progressive M-wave coefficient forest per association."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = results["summary"]
    paths = []
    for selection in selections:
        mask = pd.Series(True, index=summary.index)
        for column, value in selection.items():
            mask &= summary[column].astype(str).eq(str(value))
        if mask.sum() != 1:
            raise ValueError(
                f"Expected one Step 5C summary row for {selection}; "
                f"found {int(mask.sum())}."
            )
        row = summary.loc[mask].iloc[0]
        records = []
        for model_name, label in model_order:
            estimate = row.get(f"estimate_{model_name}", np.nan)
            if pd.isna(estimate):
                continue
            records.append({
                "model": label,
                "estimate": estimate,
                "ci_low": row.get(f"ci_low_{model_name}", np.nan),
                "ci_high": row.get(f"ci_high_{model_name}", np.nan),
                "p_value": row.get(f"p_value_{model_name}", np.nan),
            })
        forest = pd.DataFrame(records)
        y = np.arange(len(forest))[::-1]
        estimates = forest["estimate"].to_numpy(dtype=float)
        low = forest["ci_low"].to_numpy(dtype=float)
        high = forest["ci_high"].to_numpy(dtype=float)
        fig, ax = plt.subplots(figsize=(8.7, 4.8 + 0.28 * len(forest)))
        ax.errorbar(
            estimates, y,
            xerr=np.vstack([estimates - low, high - estimates]),
            fmt="o", color="#6A5ACD", capsize=3, linewidth=1.5, markersize=6,
        )
        ax.axvline(
            0, color="#555555", linestyle="--", linewidth=1,
            alpha=0.22, zorder=0,
        )
        ax.set_yticks(y, forest["model"])
        ax.set_xlabel("Standardized M-wave-change coefficient [95% CI]")
        ax.grid(axis="x", alpha=0.16)
        span = ax.get_xlim()[1] - ax.get_xlim()[0]
        for position, (_, item) in zip(y, forest.iterrows()):
            ax.text(
                item["ci_high"] + 0.025 * span, position,
                format_p_value(item["p_value"]),
                va="center", fontsize=8.6,
            )
        contrast_label = format_qif_position(row["contrast"])
        ax.set_title(
            f"{outcome_labels.get(row['torque_outcome'], row['torque_outcome'])}\n"
            f"{row['signal_label']}: {contrast_label}",
            fontsize=12, pad=8,
        )
        fig.tight_layout()
        stem = safe_filename(
            f"step5c_{row['torque_outcome']}_{row['signal']}_{row['contrast']}_forest"
        )
        path = bounded_output_path(output_dir / f"{stem}.png")
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        paths.append(path)
    return paths


def plot_paired_trajectory_figures(
    audit,
    *,
    output_dir,
    family_colors=None,
    measure_colors=None,
    position_labels=None,
    dpi=300,
    show=True,
):
    """Export one participant-level trajectory figure per physiological measure."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    positions = audit["positions"].copy()
    tests = audit["tests"].copy()
    contrasts = audit["contrasts"]
    family_colors = family_colors or {
        "Neuromuscular fatigue": "#7A6BB7",
        "M-wave excitability": "#2B8CBE",
    }
    measure_colors = measure_colors or {}
    position_labels = position_labels or {
        "Baseline": "Pre-QIF baseline",
        "First": "First QIF Set",
        "Second": "Second QIF Set",
        "Second Last": "Second Last QIF Set",
        "Last": "Last QIF Set",
    }
    order = audit.get(
        "position_order",
        ["Baseline", "Second Last", "Last"],
    )
    order = [position for position in order if position in positions["position"].unique()]
    x = np.arange(len(order))

    def stars(p):
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return "ns"

    paths = []
    for measure, block in positions.groupby("measure", observed=True):
        metadata = block.iloc[0]
        family = metadata["family"]
        color = measure_colors.get(
            measure, family_colors.get(family, DEFAULT_OLS_COLOR)
        )
        wide = block.pivot_table(
            index="participant_id", columns="position",
            values="value", aggfunc="mean",
        ).reindex(columns=order)
        fig, ax = plt.subplots(figsize=(6.6, 5.0))
        for _, row in wide.iterrows():
            ax.plot(x, row.to_numpy(float), color=color, lw=0.9, alpha=0.16)
        means = wide.mean().to_numpy(float)
        sem = wide.sem().to_numpy(float)
        count = wide.count().to_numpy(float)
        from scipy.stats import t as student_t
        ci = np.array([
            student_t.ppf(0.975, n - 1) * se if n > 1 else np.nan
            for n, se in zip(count, sem)
        ])
        ax.errorbar(
            x, means, yerr=ci, color=color, marker="o", ms=7.5,
            mec="white", mew=0.8, lw=2.5, capsize=4,
            label="Mean ± 95% CI", zorder=3,
        )
        observed = wide.to_numpy(float)
        low, high = np.nanmin(observed), np.nanmax(observed)
        span = max(high - low, 1.0)
        test_block = tests.loc[tests["measure"].eq(measure)].set_index("contrast")
        bracket_number = 0
        position_x = {position: index for index, position in enumerate(order)}
        contrast_x = {
            contrast: (position_x[earlier], position_x[later])
            for contrast, (earlier, later) in contrasts.items()
            if earlier in position_x and later in position_x
        }
        for contrast, (x0, x1) in contrast_x.items():
            if contrast not in test_block.index:
                continue
            row = test_block.loc[contrast]
            if not bool(row["fdr_significant"]):
                continue
            y = high + (0.06 + 0.10 * bracket_number) * span
            h = 0.025 * span
            ax.plot([x0, x0, x1, x1], [y, y+h, y+h, y], color=color, lw=1.3)
            ax.text((x0+x1)/2, y+h, stars(row["fdr_p"]), ha="center",
                    va="bottom", color=color, weight="bold", fontsize=11)
            bracket_number += 1
        lines = []
        for contrast in contrasts:
            if contrast not in test_block.index:
                continue
            row = test_block.loc[contrast]
            lines.append(
                f"{contrast}: Δ={row['mean_change']:.2f} {metadata['unit']}; "
                f"{format_p_value(row['p_value'])}; "
                f"FDR {format_p_value(row['fdr_p'])}"
            )
        ax.text(
            0.02, 0.98, "\n".join(lines), transform=ax.transAxes,
            ha="left", va="top", fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C7CBD0", alpha=0.92),
        )
        ax.set_ylim(low - 0.08*span, high + (0.20 + 0.15*max(bracket_number, 1))*span)
        ax.set_xticks(x, [position_labels[p] for p in order])
        ax.set_ylabel(f"{metadata['measure_label']} ({metadata['unit']})")
        ax.set_title(metadata["measure_label"], fontsize=12, pad=8)
        ax.legend(loc="lower left", frameon=False)
        fig.tight_layout()
        path = bounded_output_path(output_dir / f"{safe_filename(measure)}_trajectory.png")
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        paths.append(path)
    return paths


def export_trajectory_summary_tables(
    tests,
    *,
    output_dir,
    stem="step8_physiological_trajectory_tests",
    dpi=400,
    show=True,
):
    """Save the complete trajectory screen and readable family-specific tables."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table = tests.copy()
    required = {
        "family", "measure_label", "unit", "contrast", "n", "mean_change",
        "ci_low", "ci_high", "p_value", "fdr_p", "cohens_dz",
        "wilcoxon_p", "fdr_significant",
    }
    missing = sorted(required.difference(table.columns))
    if missing:
        raise KeyError(f"Trajectory summary is missing columns: {missing}")
    table = table.sort_values(
        ["family", "measure_label", "contrast"], kind="stable"
    ).reset_index(drop=True)
    csv_path = output_dir / f"{stem}.csv"
    table.to_csv(csv_path, index=False)

    display_table = table.assign(
        measure=lambda frame: frame["measure_label"].str.replace(
            r"\s+Set (?:Drift|Levels)$",
            "",
            regex=True,
        ),
        change_ci=lambda frame: frame.apply(
            lambda row: (
                f"{row['mean_change']:.2f} "
                f"[{row['ci_low']:.2f}, {row['ci_high']:.2f}]"
            ), axis=1,
        ),
        paired_p=lambda frame: frame["p_value"].map(format_significance_level),
        fdr=lambda frame: frame["fdr_p"].map(format_significance_level),
        effect=lambda frame: frame["cohens_dz"].map(lambda value: f"{value:.2f}"),
        rank_p=lambda frame: frame["wilcoxon_p"].map(format_significance_level),
    )
    columns = [
        "measure", "unit", "contrast", "n", "change_ci", "paired_p",
        "fdr", "effect", "rank_p",
    ]
    labels = [
        "Measure", "Unit", "Contrast", "n", "Mean change [95% CI]",
        "Paired p", "FDR p", "Cohen's dz", "Wilcoxon p",
    ]
    outputs = {"csv_path": csv_path, "table": table, "figures": {}}
    for family, family_table in display_table.groupby("family", observed=True):
        view = family_table[columns].copy()
        row_count = len(view)
        fig_height = max(3.2, 0.43 * row_count + 1.75)
        fig, ax = plt.subplots(figsize=(14.2, fig_height))
        ax.axis("off")
        title = f"{family}: QIF trajectory change tests"
        ax.set_title(title, fontsize=13, weight="bold", y=0.94, pad=0)
        mpl_table = ax.table(
            cellText=view.values,
            colLabels=labels,
            cellLoc="center",
            colLoc="center",
            bbox=[0.0, 0.14, 1.0, 0.78],
            colWidths=[0.31, 0.06, 0.14, 0.04, 0.17, 0.075, 0.075, 0.075, 0.085],
        )
        mpl_table.auto_set_font_size(False)
        mpl_table.set_fontsize(8.6)
        for (row, col), cell in mpl_table.get_celld().items():
            cell.set_edgecolor("#D4D8DC")
            cell.set_linewidth(0.55)
            if row == 0:
                cell.set_facecolor("#E7ECF2")
                cell.set_text_props(weight="bold", color="#1F2933")
            else:
                cell.set_facecolor("#FFFFFF" if row % 2 else "#F7F8FA")
                source = family_table.iloc[row - 1]
                if bool(source["fdr_significant"]):
                    mpl_table[(row, 6)].set_facecolor("#A8DDB5")
                    mpl_table[(row, 6)].set_text_props(weight="bold")
        ax.text(
            0.0, 0.125,
            "Paired participant-level tests use V1/V2 mean values after "
            "visit-specific position alignment. FDR is controlled across "
            "the prespecified contrasts within each measure; Wilcoxon p is "
            "a distributional sensitivity.",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.2,
            color="#4B5563",
        )
        safe_family = safe_filename(family.lower())
        png_path = output_dir / f"{stem}_{safe_family}.png"
        pdf_path = output_dir / f"{stem}_{safe_family}.pdf"
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        outputs["figures"][family] = {"png_path": png_path, "pdf_path": pdf_path}
    return outputs


def export_mechanistic_correspondence_sensitivity_tables(
    screen,
    *,
    output_dir,
    stem="mechanistic_correspondence_sensitivity",
    outcome_labels=None,
    nominal_alpha=0.05,
    dpi=400,
    show=True,
):
    """Export sensitivity tables for associations nominal at any model stage."""
    stages = [
        ("Predictor only", "predictor_only"),
        ("+ Sex", "sex_plus_predictor"),
        ("+ Sex + starting M-wave", "sex_mwave_start_plus_predictor"),
        (
            "+ Sex + predictor starting magnitude",
            "sex_predictor_start_plus_predictor",
        ),
        (
            "+ Sex + both starting magnitudes",
            "sex_both_starts_plus_predictor",
        ),
    ]
    outcome_labels = outcome_labels or {
        "Last - Baseline": "Whole-QIF proximal M-wave amplitude change",
        "Last - Second Last": "Terminal proximal M-wave amplitude change",
    }
    required = {"mwave_contrast", "mechanism_family", "mechanism_label"}
    for _, suffix in stages:
        required.update({
            f"estimate_{suffix}", f"ci_low_{suffix}", f"ci_high_{suffix}",
            f"p_value_{suffix}", f"fdr_p_{suffix}",
            f"adj_r_squared_{suffix}",
        })
    missing = sorted(required.difference(screen.columns))
    if missing:
        raise KeyError(f"Mechanistic correspondence screen is missing: {missing}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source = screen.copy()
    nominal = pd.Series(False, index=source.index)
    for _, suffix in stages:
        nominal |= pd.to_numeric(
            source[f"p_value_{suffix}"], errors="coerce"
        ).lt(nominal_alpha)
    source = source.loc[nominal].sort_values(
        ["mwave_contrast", "mechanism_family", "mechanism_label"],
        kind="stable",
    )

    rows = []
    for _, row in source.iterrows():
        for stage_label, suffix in stages:
            values = {
                field: pd.to_numeric(
                    pd.Series([row[f"{field}_{suffix}"]]), errors="coerce"
                ).iloc[0]
                for field in (
                    "estimate", "ci_low", "ci_high", "p_value", "fdr_p",
                    "adj_r_squared",
                )
            }
            rows.append({
                "M-wave outcome": outcome_labels.get(
                    row["mwave_contrast"], row["mwave_contrast"]
                ),
                "Mechanism": row["mechanism_family"],
                "Predictor": row["mechanism_label"],
                "Adjustment stage": stage_label,
                "Beta": values["estimate"],
                "CI low": values["ci_low"],
                "CI high": values["ci_high"],
                "Nominal p": values["p_value"],
                "FDR p": values["fdr_p"],
                "Adjusted R2": values["adj_r_squared"],
                "Nominally significant": (
                    pd.notna(values["p_value"])
                    and values["p_value"] < nominal_alpha
                ),
                "FDR significant": (
                    pd.notna(values["fdr_p"])
                    and values["fdr_p"] < nominal_alpha
                ),
            })
    table = pd.DataFrame(rows)
    csv_path = output_dir / f"{stem}.csv"
    table.to_csv(csv_path, index=False)

    outputs = {"table": table, "csv_path": csv_path, "figures": {}}
    if table.empty:
        return outputs

    columns = [
        "Mechanism", "Predictor", "Adjustment stage", "Beta", "95% CI",
        "Nominal p", "FDR p", "Adjusted R2",
    ]
    labels = [
        "Mechanism", "Predictor", "Adjustment stage", "beta", "95% CI",
        "Nominal p", "FDR p", "Adjusted R²",
    ]
    for outcome, block in table.groupby("M-wave outcome", sort=False):
        view = block.assign(
            Beta=lambda frame: frame["Beta"].map(
                lambda value: f"{value:.2f}" if pd.notna(value) else "NA"
            ),
            **{
                "95% CI": lambda frame: frame.apply(
                    lambda row: (
                        f"[{row['CI low']:.2f}, {row['CI high']:.2f}]"
                        if pd.notna(row["CI low"]) and pd.notna(row["CI high"])
                        else "NA"
                    ), axis=1,
                ),
                "Nominal p": lambda frame: frame["Nominal p"].map(
                    format_significance_level
                ),
                "FDR p": lambda frame: frame["FDR p"].map(
                    format_significance_level
                ),
                "Adjusted R2": lambda frame: frame["Adjusted R2"].map(
                    lambda value: f"{value:.2f}" if pd.notna(value) else "NA"
                ),
            },
        )
        row_count = len(view)
        fig, ax = plt.subplots(figsize=(18.0, max(4.0, 0.37 * row_count + 1.8)))
        ax.axis("off")
        ax.set_title(
            f"Mechanistic correspondence sensitivity\n{outcome}",
            fontsize=13, weight="bold", y=0.95, pad=0,
        )
        mpl_table = ax.table(
            cellText=view[columns].values,
            colLabels=labels,
            cellLoc="center",
            colLoc="center",
            bbox=[0.0, 0.13, 1.0, 0.78],
            colWidths=[0.08, 0.25, 0.22, 0.06, 0.12, 0.08, 0.08, 0.09],
        )
        mpl_table.auto_set_font_size(False)
        mpl_table.set_fontsize(8.5)
        for (row_number, column_number), cell in mpl_table.get_celld().items():
            cell.set_edgecolor("#D4D8DC")
            cell.set_linewidth(0.55)
            if row_number == 0:
                cell.set_facecolor("#E7ECF2")
                cell.set_text_props(weight="bold", color="#1F2933")
                continue
            source_row = block.iloc[row_number - 1]
            if bool(source_row["FDR significant"]):
                cell.set_facecolor("#3FA65A")
                cell.set_text_props(color="white", weight="bold")
            elif bool(source_row["Nominally significant"]):
                cell.set_facecolor("#FFF2CC")
            else:
                cell.set_facecolor("#FFFFFF" if row_number % 2 else "#F7F8FA")
        ax.text(
            0.0, 0.115,
            "Yellow denotes nominal p<0.05; green denotes FDR p<0.05. "
            "Starting M-wave magnitude is the earlier proximal amplitude; "
            "predictor starting magnitude is the corresponding earlier-set "
            "EMG or NMF value.",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.4,
            color="#4B5563",
        )
        path = bounded_output_path(
            output_dir / f"{stem}_{safe_filename(outcome)}.png"
        )
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        outputs["figures"][outcome] = path
    return outputs


def export_psd_mwave_sensitivity_forests(
    covariate_table,
    *,
    output_dir,
    outcome_labels=None,
    dpi=400,
    show=True,
):
    """Export individual PSD coefficient-progression and M-wave forests."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outcome_labels = outcome_labels or {
        "MVDC_peak_torque_terminal_change": "Terminal MVDC peak-torque change",
        "MVIC_peak_torque_terminal_change": "Terminal MVIC peak-torque change",
        "MVDC Peak Torque (Nm) Absolute Change": "Whole-QIF MVDC peak-torque change",
        "MVIC Delta Peak Torque (Nm) Absolute Change": "Whole-QIF MVIC peak-torque change",
    }
    stages = [
        ("Predictor-only OLS", "predictor_only"),
        ("+ Sex", "sex_adjusted"),
        (
            "+ Full ANCOVA",
            "force_state",
        ),
        (
            "+ Matched M-wave response",
            "mwave_adjusted",
        ),
    ]
    paths = []
    for _, row in covariate_table.iterrows():
        estimates = np.array([row[f"estimate_{suffix}"] for _, suffix in stages])
        lows = np.array([row[f"ci_low_{suffix}"] for _, suffix in stages])
        highs = np.array([row[f"ci_high_{suffix}"] for _, suffix in stages])
        p_values = np.array([row[f"p_value_{suffix}"] for _, suffix in stages])
        adjusted_r2 = np.array([
            row[f"adj_r_squared_{suffix}"] for _, suffix in stages
        ])
        y = np.arange(len(stages))[::-1]
        fig, ax = plt.subplots(figsize=(9.2, 4.8))
        ax.axvline(0, color="#444444", lw=1.0, ls="--", alpha=0.30, zorder=0)
        for index, _ in enumerate(stages):
            color = "#B5476B" if p_values[index] < 0.05 else "#707070"
            ax.errorbar(
                estimates[index], y[index],
                xerr=[[estimates[index] - lows[index]], [highs[index] - estimates[index]]],
                fmt="none", ecolor="#666666", elinewidth=1.2,
                capsize=3, zorder=2,
            )
            ax.scatter(estimates[index], y[index], color=color, s=48, zorder=3)
            ax.text(
                highs[index], y[index],
                f"  beta={estimates[index]:.2f}; "
                f"{format_p_value(p_values[index])}; "
                f"adj. R²={adjusted_r2[index]:.2f}",
                va="center", fontsize=8.2,
            )
        ax.set_yticks(y, [label for label, _ in stages])
        ax.set_xlabel("Standardized PSD predictor coefficient (beta) [95% CI]")
        outcome = outcome_labels.get(row["torque_outcome"], row["torque_outcome"])
        predictor = str(row["variable_clean"])
        contrast = format_qif_position(row["contrast"])
        ax.set_title(
            f"{outcome} ~ {predictor}\n{contrast}", fontsize=12, pad=8,
        )
        ax.grid(axis="x", alpha=0.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        x_left = min(0.0, np.nanmin(lows))
        x_span = max(np.nanmax(highs) - x_left, 0.5)
        ax.set_xlim(x_left - 0.04 * x_span, np.nanmax(highs) + 0.42 * x_span)
        fig.tight_layout()
        path = bounded_output_path(
            output_dir / (
                f"psd_mwave_progression_{safe_filename(row['torque_outcome'])}_"
                f"{safe_filename(predictor)}_{safe_filename(row['contrast'])}.png"
            )
        )
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        if show:
            plt.show()
        plt.close(fig)
        paths.append(path)

    mwave = covariate_table.copy()
    labels = mwave.apply(
        lambda row: (
            f"{outcome_labels.get(row['torque_outcome'], row['torque_outcome'])} "
            "~ terminal proximal M-wave change\n"
            f"PSD predictor: {row['variable_clean']} escalation"
        ), axis=1,
    )
    y = np.arange(len(mwave))[::-1]
    estimates = mwave["estimate_mwave_change_adjusted"].to_numpy(float)
    lows = mwave["ci_low_mwave_change_adjusted"].to_numpy(float)
    highs = mwave["ci_high_mwave_change_adjusted"].to_numpy(float)
    colors = [
        "#00897B" if "MVDC" in value else "#E69F00"
        for value in mwave["torque_outcome"].astype(str)
    ]
    fig, ax = plt.subplots(figsize=(12.2, max(5.2, 0.76 * len(mwave) + 2.2)))
    ax.axvline(0, color="#6B7280", lw=1.0, ls="--", alpha=0.38, zorder=0)
    for index, color in enumerate(colors):
        ax.errorbar(
            estimates[index], y[index],
            xerr=[[estimates[index] - lows[index]], [highs[index] - estimates[index]]],
            fmt="o", ms=7, color=color, ecolor=color, elinewidth=1.8,
            capsize=3.5,
        )
        p_value = mwave.iloc[index]["p_value_mwave_change_adjusted"]
        ax.text(highs[index] + 0.025, y[index],
                f"M-wave {format_p_value(p_value)}",
                va="center", fontsize=8.5)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Adjusted proximal M-wave-change coefficient (beta) [95% CI]")
    ax.set_title(
        "Fully adjusted terminal torque-M-wave associations within PSD models",
        fontsize=12, pad=8,
    )
    ax.grid(axis="x", alpha=0.18)
    fig.subplots_adjust(left=0.42, right=0.94, bottom=0.23, top=0.86)
    fig.text(
        0.01, 0.08,
        "Models adjust for the named PSD predictor, starting PSD magnitude, sex, "
        "body mass, corresponding pre-QIF and Second Last torque, and Second Last "
        "proximal M-wave amplitude.\nDisplayed p-values are nominal tests of the "
        "terminal M-wave-change coefficient and are not FDR corrected.",
        ha="left", va="bottom", fontsize=8.2, color="#4B5563",
    )
    mwave_path = output_dir / "adjusted_mwave_coefficients_terminal_psd_models.png"
    fig.savefig(mwave_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)
    return {"progression_paths": paths, "mwave_path": mwave_path}


def export_psd_mwave_covariate_table_figure(
    covariate_table,
    *,
    title,
    output_stem,
    dpi=400,
    show=True,
):
    """Export a compact supplementary PSD/M-wave covariate table figure."""
    outcome_labels = {
        "MVDC Peak Torque (Nm) Absolute Change": (
            "Whole-QIF MVDC\npeak-torque change"
        ),
        "MVIC Delta Peak Torque (Nm) Absolute Change": (
            "Whole-QIF MVIC\npeak-torque change"
        ),
        "MVDC_peak_torque_terminal_change": (
            "Terminal MVDC\npeak-torque change"
        ),
        "MVIC_peak_torque_terminal_change": (
            "Terminal MVIC\npeak-torque change"
        ),
    }
    rows = []
    for _, row in covariate_table.iterrows():
        rows.append({
            "Outcome": outcome_labels.get(
                row["torque_outcome"],
                str(row["torque_outcome"]).replace("_", " "),
            ),
            "PSD predictor": textwrap.fill(str(row["variable_clean"]), width=18),
            "Contrast": format_qif_position(row["contrast"]),
            "OLS beta (p)": (
                f"{row['estimate_predictor_only']:.2f} "
                f"({format_p_value(row['p_value_predictor_only'])})"
            ),
            "Full ANCOVA\nbeta (p)": (
                f"{row['estimate_force_state']:.2f} "
                f"({format_p_value(row['p_value_force_state'])})"
            ),
            "+ M-wave\nbeta (p)": (
                f"{row['estimate_mwave_adjusted']:.2f} "
                f"({format_p_value(row['p_value_mwave_adjusted'])})"
            ),
            "FDR p": format_significance_level(
                row["fdr_p_mwave_adjusted"], prefix="p"
            ),
            "Full ANCOVA\nadj. R²": f"{row['adj_r_squared_force_state']:.2f}",
            "+ M-wave\nadj. R²": f"{row['adj_r_squared_mwave_adjusted']:.2f}",
            "Delta adj. R²": f"{row['incremental_adj_r_squared_mwave']:.2f}",
            "_robust": bool(row["fdr_p_mwave_adjusted"] < 0.05),
            "_delta_adj_r2": float(row["incremental_adj_r_squared_mwave"]),
        })
    view = pd.DataFrame(rows)
    robust = view.pop("_robust").to_numpy(bool)
    delta_adj_r2 = view.pop("_delta_adj_r2").to_numpy(float)
    robust_delta = np.clip(delta_adj_r2[robust], 0.0, None)
    delta_max = np.nanmax(robust_delta) if robust_delta.size else 0.0
    green_cmap = plt.get_cmap("Greens")
    fig, ax = plt.subplots(figsize=(18.0, max(3.2, 0.52 * len(view) + 1.8)))
    ax.axis("off")
    ax.set_title(title, fontsize=13, weight="bold", y=0.93, pad=0)
    table = ax.table(
        cellText=view.values, colLabels=view.columns, cellLoc="center",
        colLoc="center", bbox=[0.0, 0.18, 1.0, 0.68],
        colWidths=[
            0.15, 0.09, 0.15, 0.10, 0.12, 0.12,
            0.06, 0.10, 0.10, 0.09,
        ],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.7)
    delta_column = list(view.columns).index("Delta adj. R²")
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#D4D8DC")
        cell.set_linewidth(0.55)
        if row == 0:
            cell.set_facecolor("#E7ECF2")
            cell.set_text_props(weight="bold")
        else:
            if robust[row - 1] and column == delta_column:
                relative_delta = (
                    max(delta_adj_r2[row - 1], 0.0) / delta_max
                    if delta_max > 0 else 0.0
                )
                shade = 0.20 + 0.58 * relative_delta
                cell.set_facecolor(green_cmap(shade))
                cell.set_text_props(
                    weight="bold",
                    color="white" if shade >= 0.62 else "#173B24",
                )
            else:
                cell.set_facecolor("#FFFFFF" if row % 2 else "#F7F8FA")
    ax.text(
        0.0, 0.155,
        "Full ANCOVA adjusts for sex, body mass, corresponding pre-QIF torque, "
        "corresponding Second Last torque, and starting PSD magnitude.\n"
        "M-wave models "
        "add matched proximal First Phase amplitude change and starting amplitude.\n"
        "Green incremental adjusted-R² cells identify relationships remaining significant "
        "after M-wave adjustment and Step 10 FDR correction; darker green indicates a larger "
        "incremental contribution from the M-wave terms.",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.2,
        color="#4B5563",
    )
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_stem.with_suffix(".png")
    pdf_path = output_stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)
    return {"png_path": png_path, "pdf_path": pdf_path, "table": view}

