"""Reusable HC3 model audits for Study 1 QIF performance analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests



def add_complete_ancova_bh(frame, *, predictor_model, complete_model, family_columns=()):
    """Correct focal tests separately by model, using the full existing family.

    Call before significance filtering. Missing fits remain missing; covariate
    terms are not members of the focal-predictor testing family.
    """
    groups = (list(frame.groupby(list(family_columns), observed=True,
                               dropna=False).groups.values())
              if family_columns else [frame.index])
    for model, alias in [(predictor_model, "predictor_only"),
                         (complete_model, "complete_ancova")]:
        p_column = "p_value_" + model
        if p_column not in frame:
            raise KeyError(p_column)
        values = pd.to_numeric(frame[p_column], errors="raise")
        if ((values.dropna() < 0) | (values.dropna() > 1)).any():
            raise ValueError("Invalid probability in " + p_column)
        corrected = pd.Series(np.nan, index=frame.index, dtype=float)
        for index in groups:
            valid = values.loc[index].dropna().index
            if len(valid):
                corrected.loc[valid] = multipletests(values.loc[valid], method="fdr_bh")[1]
        native = "fdr_p_" + model
        if native in frame and not np.allclose(frame[native], corrected,
                                               equal_nan=True, atol=1e-12):
            raise ValueError("Existing BH family disagrees for " + native)
        frame[native] = corrected
        frame["fdr_p_" + alias] = corrected
    frame["complete_ancova_fdr_significant"] = frame["fdr_p_complete_ancova"] < 0.05
    return frame

def _z_score(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    sd = values.std(ddof=1)
    if pd.isna(sd) or sd == 0:
        return pd.Series(np.nan, index=series.index, dtype=float)
    return (values - values.mean()) / sd


def run_emg_torque_preservation_audit(
    exposures: pd.DataFrame,
    *,
    torque_outcomes: pd.DataFrame,
    body_mass: pd.DataFrame,
    family_label: str,
    output_dir: str | Path,
    outcome_labels: Mapping[str, str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Run one family-specific whole-QIF torque-preservation audit.

    The final ANCOVA is identical for MVDC and MVIC:
    sex + corresponding fresh torque + body mass + EMG predictor.
    Earlier EMG magnitude is tested only for trajectory contrasts.
    """
    metadata_columns = [
        "stream", "family", "variable_clean", "summary_type", "summary_label",
    ]
    required_exposure = {
        "participant_id", "sex", "exposure_value", "earlier_magnitude",
        *metadata_columns,
    }
    missing = sorted(required_exposure.difference(exposures.columns))
    if missing:
        raise KeyError(f"EMG exposure table is missing: {missing}")

    required_outcomes = {
        "participant_id", "torque_outcome", "whole_qif_torque_change",
        "pre_qif_torque",
    }
    missing = sorted(required_outcomes.difference(torque_outcomes.columns))
    if missing:
        raise KeyError(f"Torque-outcome table is missing: {missing}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outcome_labels = {} if outcome_labels is None else dict(outcome_labels)
    analysis = (
        exposures.merge(
            torque_outcomes, on="participant_id", how="inner",
            validate="many_to_many",
        )
        .merge(
            body_mass[["participant_id", "body_mass_kg"]].drop_duplicates(
                "participant_id"
            ),
            on="participant_id", how="left", validate="many_to_one",
        )
    )

    group_columns = ["torque_outcome", *metadata_columns]
    coefficient_rows = []
    summary_rows = []
    for keys, panel in analysis.groupby(
        group_columns, observed=True, dropna=False
    ):
        metadata = dict(zip(group_columns, keys))
        panel = panel.copy()
        panel["outcome_z"] = _z_score(panel["whole_qif_torque_change"])
        panel["emg_z"] = _z_score(panel["exposure_value"])
        panel["fresh_torque_z"] = _z_score(panel["pre_qif_torque"])
        panel["body_mass_z"] = _z_score(panel["body_mass_kg"])
        panel["earlier_magnitude_z"] = _z_score(panel["earlier_magnitude"])
        is_trajectory = str(metadata["summary_type"]) == "Trajectory contrast"
        complete_columns = [
            "outcome_z", "emg_z", "fresh_torque_z", "body_mass_z", "sex",
        ]
        if is_trajectory:
            complete_columns.append("earlier_magnitude_z")
        model_data = panel.dropna(subset=complete_columns).copy()
        if (
            len(model_data) < 8
            or model_data["outcome_z"].nunique() < 2
            or model_data["emg_z"].nunique() < 2
            or model_data["sex"].nunique() < 2
        ):
            continue

        specifications = {
            "emg_only": "outcome_z ~ emg_z",
            "sex_plus_emg": (
                "outcome_z ~ C(sex, Treatment(reference='M')) + emg_z"
            ),
            "body_mass_plus_emg": (
                "outcome_z ~ C(sex, Treatment(reference='M')) "
                "+ body_mass_z + emg_z"
            ),
            "fresh_strength_plus_emg": (
                "outcome_z ~ C(sex, Treatment(reference='M')) "
                "+ fresh_torque_z + emg_z"
            ),
            "capacity": (
                "outcome_z ~ C(sex, Treatment(reference='M')) "
                "+ fresh_torque_z + body_mass_z"
            ),
            "capacity_plus_emg": (
                "outcome_z ~ C(sex, Treatment(reference='M')) "
                "+ fresh_torque_z + body_mass_z + emg_z"
            ),
        }
        if is_trajectory:
            specifications.update({
                "earlier_magnitude": (
                    "outcome_z ~ C(sex, Treatment(reference='M')) "
                    "+ fresh_torque_z + body_mass_z + earlier_magnitude_z"
                ),
                "earlier_magnitude_plus_emg": (
                    "outcome_z ~ C(sex, Treatment(reference='M')) "
                    "+ fresh_torque_z + body_mass_z "
                    "+ earlier_magnitude_z + emg_z"
                ),
            })

        fits = {}
        for model_name, formula in specifications.items():
            fitted = smf.ols(formula, data=model_data).fit(cov_type="HC3")
            fits[model_name] = fitted
            confidence = fitted.conf_int()
            for term in fitted.params.index:
                coefficient_rows.append({
                    **metadata, "family_label": family_label,
                    "model_name": model_name, "term": term,
                    "estimate": fitted.params[term],
                    "ci_low": confidence.loc[term, 0],
                    "ci_high": confidence.loc[term, 1],
                    "p_value": fitted.pvalues[term],
                    "n": int(fitted.nobs),
                    "adj_r_squared": fitted.rsquared_adj,
                    "aic": fitted.aic, "formula": fitted.model.formula,
                    "covariance_type": "HC3",
                })

        record = {
            **metadata, "family_label": family_label,
            "torque_outcome_label": outcome_labels.get(
                metadata["torque_outcome"], metadata["torque_outcome"]
            ),
            "final_model": "capacity_plus_emg",
        }
        for model_name in [
            "emg_only", "sex_plus_emg", "body_mass_plus_emg",
            "fresh_strength_plus_emg", "capacity_plus_emg",
            "earlier_magnitude_plus_emg",
        ]:
            fitted = fits.get(model_name)
            if fitted is None or "emg_z" not in fitted.params:
                continue
            confidence = fitted.conf_int().loc["emg_z"]
            suffix = "final_plus_emg" if model_name == "capacity_plus_emg" else model_name
            record.update({
                f"estimate_{suffix}": fitted.params["emg_z"],
                f"ci_low_{suffix}": confidence.iloc[0],
                f"ci_high_{suffix}": confidence.iloc[1],
                f"p_value_{suffix}": fitted.pvalues["emg_z"],
                f"adj_r_squared_{suffix}": fitted.rsquared_adj,
                f"n_{suffix}": int(fitted.nobs),
            })
        record["incremental_adj_r_squared_final_plus_emg"] = (
            fits["capacity_plus_emg"].rsquared_adj - fits["capacity"].rsquared_adj
        )
        if is_trajectory:
            record["incremental_adj_r_squared_earlier_magnitude_plus_emg"] = (
                fits["earlier_magnitude_plus_emg"].rsquared_adj
                - fits["earlier_magnitude"].rsquared_adj
            )
        summary_rows.append(record)

    models = pd.DataFrame(coefficient_rows)
    screen = pd.DataFrame(summary_rows)
    screen["fdr_p_emg_only"] = np.nan
    for _, index in screen.groupby(
        ["torque_outcome", "summary_type"], observed=True
    ).groups.items():
        valid = screen.loc[index, "p_value_emg_only"].dropna().index
        if len(valid):
            screen.loc[valid, "fdr_p_emg_only"] = multipletests(
                screen.loc[valid, "p_value_emg_only"], method="fdr_bh"
            )[1]

    add_complete_ancova_bh(screen, predictor_model="emg_only", complete_model="final_plus_emg", family_columns=["torque_outcome", "summary_type"])
    screen["unadjusted_p_lt_0_05"] = screen["p_value_emg_only"] < 0.05
    screen["unadjusted_fdr_significant"] = screen["fdr_p_emg_only"] < 0.05
    screen["independent_of_sex"] = screen["p_value_sex_plus_emg"] < 0.05
    screen["independent_of_body_mass"] = screen["p_value_body_mass_plus_emg"] < 0.05
    screen["independent_of_fresh_torque"] = (
        screen["p_value_fresh_strength_plus_emg"] < 0.05
    )
    screen["independent_in_final_pathway"] = screen["p_value_final_plus_emg"] < 0.05
    earlier_flag = pd.Series(pd.NA, index=screen.index, dtype="boolean")
    earlier_column = "p_value_earlier_magnitude_plus_emg"
    if earlier_column in screen:
        tested = screen[earlier_column].notna()
        earlier_flag.loc[tested] = screen.loc[tested, earlier_column] < 0.05
    screen["independent_of_earlier_magnitude"] = earlier_flag
    screen["direction_stable"] = (
        np.sign(screen["estimate_emg_only"])
        == np.sign(screen["estimate_final_plus_emg"])
    )

    notable = screen.loc[
        screen["unadjusted_p_lt_0_05"] | screen["unadjusted_fdr_significant"]
    ].sort_values(
        ["unadjusted_fdr_significant", "fdr_p_emg_only", "p_value_emg_only"],
        ascending=[False, True, True],
    )
    analysis.to_csv(output_dir / "analysis_input.csv", index=False)
    models.to_csv(output_dir / "all_model_coefficients.csv", index=False)
    screen.to_csv(output_dir / "emg_summary_screen.csv", index=False)
    notable.to_csv(output_dir / "notable_screen.csv", index=False)
    print(
        f"{family_label}: {len(screen)} tests; "
        f"{int(screen['unadjusted_p_lt_0_05'].sum())} nominal, "
        f"{int(screen['unadjusted_fdr_significant'].sum())} FDR-significant, "
        f"{int(screen['independent_in_final_pathway'].sum())} significant "
        "after sex, corresponding fresh torque, and body-mass adjustment."
    )
    return {"analysis": analysis, "models": models, "screen": screen, "notable": notable}


def run_phenotype_hierarchy_audit(
    analysis: pd.DataFrame,
    *,
    predictor_col: str,
    predictor_kind: str,
    family_label: str,
    output_dir: str | Path,
    outcome_col: str = "outcome",
    outcome_value_col: str = "outcome_value",
    fresh_strength_col: str = "fresh_strength",
    body_mass_col: str = "body_mass_kg",
    sex_col: str = "sex",
    reference_group: str = "Fast",
    group_order: Sequence[str] | None = None,
    outcome_labels: Mapping[str, str] | None = None,
    fdr_within_outcome: bool = False,
) -> dict[str, pd.DataFrame]:
    """Run the common HC3 phenotype hierarchy for one hypothesis substep.

    The hierarchy matches the focused performance screens: predictor only,
    sex adjustment, body-mass adjustment, corresponding fresh-strength
    adjustment, and the combined capacity ANCOVA. All nested models use the
    complete-case sample required by the combined model.
    """
    predictor_kind = str(predictor_kind).strip().lower()
    if predictor_kind not in {"categorical", "continuous"}:
        raise ValueError("predictor_kind must be 'categorical' or 'continuous'.")

    required = {
        "participant_id", outcome_col, outcome_value_col, predictor_col,
        fresh_strength_col, body_mass_col, sex_col,
    }
    missing = sorted(required.difference(analysis.columns))
    if missing:
        raise KeyError(f"Phenotype audit input is missing: {missing}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outcome_labels = {} if outcome_labels is None else dict(outcome_labels)
    working = analysis.copy()
    coefficient_rows = []

    for outcome, panel in working.groupby(outcome_col, observed=True):
        panel = panel.copy()
        panel["outcome_z"] = _z_score(panel[outcome_value_col])
        panel["fresh_strength_z"] = _z_score(panel[fresh_strength_col])
        panel["body_mass_z"] = _z_score(panel[body_mass_col])
        panel[sex_col] = panel[sex_col].astype(str).str.strip().str.upper()

        if predictor_kind == "continuous":
            panel["phenotype_z"] = _z_score(panel[predictor_col])
            predictor_term = "phenotype_z"
            focal_prefix = "phenotype_z"
        else:
            panel[predictor_col] = panel[predictor_col].astype(str).str.strip()
            if group_order is not None:
                panel = panel[panel[predictor_col].isin(group_order)].copy()
            predictor_term = (
                f"C({predictor_col}, Treatment(reference='{reference_group}'))"
            )
            focal_prefix = f"C({predictor_col}"

        complete_columns = [
            "outcome_z", predictor_col, fresh_strength_col, body_mass_col,
            sex_col,
        ]
        model_data = panel.dropna(subset=complete_columns).copy()
        model_data = model_data[model_data[sex_col].isin(["M", "F"])].copy()
        if predictor_kind == "categorical":
            model_data = model_data.loc[
                ~model_data[predictor_col].isin(["", "nan", "None", "NaN"])
            ].copy()
        if (
            len(model_data) < 8
            or model_data["outcome_z"].nunique() < 2
            or model_data[predictor_col].nunique() < 2
            or model_data[sex_col].nunique() < 2
        ):
            continue

        specifications = {
            "predictor_only": f"outcome_z ~ {predictor_term}",
            "sex_plus_predictor": (
                f"outcome_z ~ C({sex_col}, Treatment(reference='M')) "
                f"+ {predictor_term}"
            ),
            "body_mass_plus_predictor": (
                f"outcome_z ~ C({sex_col}, Treatment(reference='M')) "
                f"+ body_mass_z + {predictor_term}"
            ),
            "fresh_strength_plus_predictor": (
                f"outcome_z ~ C({sex_col}, Treatment(reference='M')) "
                f"+ fresh_strength_z + {predictor_term}"
            ),
            "capacity": (
                f"outcome_z ~ C({sex_col}, Treatment(reference='M')) "
                "+ body_mass_z + fresh_strength_z"
            ),
            "capacity_plus_predictor": (
                f"outcome_z ~ C({sex_col}, Treatment(reference='M')) "
                f"+ body_mass_z + fresh_strength_z + {predictor_term}"
            ),
        }

        for model_name, formula in specifications.items():
            fitted = smf.ols(formula, data=model_data).fit(cov_type="HC3")
            confidence = fitted.conf_int()
            for term in fitted.params.index:
                coefficient_rows.append({
                    "family_label": family_label,
                    "outcome": outcome,
                    "outcome_label": outcome_labels.get(outcome, outcome),
                    "predictor_col": predictor_col,
                    "predictor_kind": predictor_kind,
                    "model_name": model_name,
                    "term": term,
                    "is_focal_term": term == focal_prefix or term.startswith(focal_prefix),
                    "estimate": fitted.params[term],
                    "ci_low": confidence.loc[term, 0],
                    "ci_high": confidence.loc[term, 1],
                    "p_value": fitted.pvalues[term],
                    "n": int(fitted.nobs),
                    "adj_r_squared": fitted.rsquared_adj,
                    "aic": fitted.aic,
                    "formula": fitted.model.formula,
                    "covariance_type": "HC3",
                })

    models = pd.DataFrame(coefficient_rows)
    if models.empty:
        empty = pd.DataFrame()
        return {"analysis": working, "models": empty, "summary": empty, "notable": empty}

    focal = models.loc[models["is_focal_term"]].copy()
    key_columns = ["outcome", "outcome_label", "term"]
    summary_rows = []
    for keys, block in focal.groupby(key_columns, observed=True, dropna=False):
        record = dict(zip(key_columns, keys))
        record.update({
            "family_label": family_label,
            "predictor_col": predictor_col,
            "predictor_kind": predictor_kind,
        })
        for model_name in [
            "predictor_only", "sex_plus_predictor",
            "body_mass_plus_predictor", "fresh_strength_plus_predictor",
            "capacity_plus_predictor",
        ]:
            match = block.loc[block["model_name"].eq(model_name)]
            if match.empty:
                continue
            row = match.iloc[0]
            for field in [
                "estimate", "ci_low", "ci_high", "p_value", "n",
                "adj_r_squared", "aic",
            ]:
                record[f"{field}_{model_name}"] = row[field]

        capacity = models.loc[
            models["outcome"].eq(record["outcome"])
            & models["model_name"].eq("capacity")
            & models["term"].eq("Intercept")
        ]
        if not capacity.empty and "adj_r_squared_capacity_plus_predictor" in record:
            record["incremental_adj_r_squared_capacity_plus_predictor"] = (
                record["adj_r_squared_capacity_plus_predictor"]
                - capacity.iloc[0]["adj_r_squared"]
            )
        summary_rows.append(record)

    summary = pd.DataFrame(summary_rows)
    summary["fdr_p_predictor_only"] = np.nan
    if fdr_within_outcome:
        groups = summary.groupby("outcome", observed=True).groups.values()
    else:
        groups = [summary.index]
    for index in groups:
        valid = summary.loc[index, "p_value_predictor_only"].dropna().index
        if len(valid):
            summary.loc[valid, "fdr_p_predictor_only"] = multipletests(
                summary.loc[valid, "p_value_predictor_only"], method="fdr_bh"
            )[1]

    summary["predictor_only_p_lt_0_05"] = summary["p_value_predictor_only"] < 0.05
    add_complete_ancova_bh(summary, predictor_model="predictor_only", complete_model="capacity_plus_predictor", family_columns=["outcome"] if fdr_within_outcome else [])
    summary["predictor_only_fdr_significant"] = summary["fdr_p_predictor_only"] < 0.05
    summary["independent_of_sex"] = summary["p_value_sex_plus_predictor"] < 0.05
    summary["persists_after_body_mass"] = (
        summary["p_value_body_mass_plus_predictor"] < 0.05
    )
    summary["persists_after_fresh_strength"] = (
        summary["p_value_fresh_strength_plus_predictor"] < 0.05
    )
    summary["persists_in_complete_ancova"] = (
        summary["p_value_capacity_plus_predictor"] < 0.05
    )
    summary["direction_stable"] = (
        np.sign(summary["estimate_predictor_only"])
        == np.sign(summary["estimate_capacity_plus_predictor"])
    )
    notable = summary.loc[
        summary["predictor_only_p_lt_0_05"]
        | summary["predictor_only_fdr_significant"]
        | summary["persists_in_complete_ancova"]
    ].sort_values(
        ["predictor_only_fdr_significant", "fdr_p_predictor_only",
         "p_value_capacity_plus_predictor"],
        ascending=[False, True, True],
    )

    working.to_csv(output_dir / "analysis_input.csv", index=False)
    models.to_csv(output_dir / "all_model_coefficients.csv", index=False)
    summary.to_csv(output_dir / "phenotype_summary.csv", index=False)
    notable.to_csv(output_dir / "notable_screen.csv", index=False)
    print(
        f"{family_label}: {len(summary)} focal tests; "
        f"{int(summary['predictor_only_p_lt_0_05'].sum())} nominal, "
        f"{int(summary['predictor_only_fdr_significant'].sum())} FDR-significant, "
        f"{int(summary['persists_in_complete_ancova'].sum())} significant in "
        "the complete ANCOVA."
    )
    return {
        "analysis": working,
        "models": models,
        "summary": summary,
        "notable": notable,
    }
def run_paired_trajectory_audit(
    data,
    *,
    participant_col="participant_id",
    measure_col="measure",
    measure_label_col="measure_label",
    family_col="family",
    position_col="position",
    value_col="value",
    unit_col="unit",
    correction_group_cols=None,
    positions=("Baseline", "Second Last", "Last"),
    contrasts=None,
):
    """Test participant-level position changes with parametric and rank sensitivity."""
    from scipy.stats import t as student_t
    from scipy.stats import ttest_1samp, wilcoxon
    from statsmodels.stats.multitest import multipletests

    if contrasts is None:
        contrasts = {
            "Baseline -> Second Last": ("Baseline", "Second Last"),
            "Baseline -> Last": ("Baseline", "Last"),
            "Second Last -> Last": ("Second Last", "Last"),
        }
    if correction_group_cols is None:
        correction_group_cols = [measure_col]
    required = {
        participant_col, measure_col, measure_label_col, family_col,
        position_col, value_col, unit_col,
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise KeyError(f"Trajectory input is missing columns: {missing}")

    clean = data.copy()
    clean[value_col] = pd.to_numeric(clean[value_col], errors="coerce")
    clean = clean.loc[clean[position_col].isin(positions)].dropna(
        subset=[participant_col, measure_col, position_col, value_col]
    )
    rows = []
    group_cols = [family_col, measure_col, measure_label_col, unit_col]
    for keys, block in clean.groupby(group_cols, observed=True):
        wide = block.pivot_table(
            index=participant_col, columns=position_col,
            values=value_col, aggfunc="mean",
        )
        for contrast, (earlier, later) in contrasts.items():
            if earlier not in wide or later not in wide:
                continue
            change = (wide[later] - wide[earlier]).dropna()
            if len(change) < 3:
                continue
            mean = float(change.mean())
            sd = float(change.std(ddof=1))
            se = sd / np.sqrt(len(change))
            t_stat, p_value = ttest_1samp(change, 0)
            try:
                _, wilcoxon_p = wilcoxon(
                    change, zero_method="wilcox", alternative="two-sided"
                )
            except ValueError:
                wilcoxon_p = np.nan
            critical = student_t.ppf(0.975, len(change) - 1)
            record = dict(zip(group_cols, keys))
            record.update({
                "contrast": contrast,
                "earlier_position": earlier,
                "later_position": later,
                "n": int(len(change)),
                "mean_change": mean,
                "sd_change": sd,
                "ci_low": mean - critical * se,
                "ci_high": mean + critical * se,
                "t_statistic": float(t_stat),
                "degrees_of_freedom": int(len(change) - 1),
                "p_value": float(p_value),
                "cohens_dz": mean / sd if sd else np.nan,
                "wilcoxon_p": float(wilcoxon_p),
            })
            rows.append(record)
    results = pd.DataFrame(rows)
    results["fdr_p"] = np.nan
    if not results.empty:
        missing_groups = sorted(set(correction_group_cols).difference(results.columns))
        if missing_groups:
            raise KeyError(
                "Trajectory FDR grouping columns are missing: "
                f"{missing_groups}"
            )
        for _, idx in results.groupby(
            list(correction_group_cols), observed=True
        ).groups.items():
            results.loc[idx, "fdr_p"] = multipletests(
                results.loc[idx, "p_value"], method="fdr_bh"
            )[1]
        results["fdr_significant"] = results["fdr_p"].lt(0.05)
    return {
        "positions": clean,
        "tests": results,
        "contrasts": contrasts,
        "position_order": list(positions),
    }


def run_mechanistic_correspondence_audit(
    data,
    *,
    outcome_col,
    predictor_col,
    sex_col="sex",
    starting_col="starting_magnitude",
    predictor_starting_col="predictor_starting_magnitude",
    group_cols,
    outcome_start_label="mwave",
    min_n=8,
):
    """Fit predictor-only, sex-adjusted, and starting-state HC3 models."""
    from statsmodels.stats.multitest import multipletests

    rows = []
    for keys, block in data.groupby(list(group_cols), observed=True):
        block = block.copy()
        for source, target in [
            (outcome_col, "outcome_z"),
            (predictor_col, "predictor_z"),
            (starting_col, "starting_z"),
            (predictor_starting_col, "predictor_starting_z"),
        ]:
            values = pd.to_numeric(
                block[source] if source in block else pd.Series(np.nan, index=block.index),
                errors="coerce",
            )
            sd = values.std(ddof=1)
            block[target] = (values - values.mean()) / sd if sd else np.nan
        block = block.dropna(subset=["outcome_z", "predictor_z", sex_col])
        if len(block) < min_n or block["predictor_z"].nunique() < 2:
            continue
        specs = {
            "predictor_only": "outcome_z ~ predictor_z",
            "sex_plus_predictor": (
                f"outcome_z ~ C({sex_col}, Treatment(reference='M')) + predictor_z"
            ),
        }
        if block["starting_z"].notna().sum() >= min_n:
            specs[f"sex_{outcome_start_label}_start_plus_predictor"] = (
                f"outcome_z ~ C({sex_col}, Treatment(reference='M')) "
                "+ starting_z + predictor_z"
            )
        if block["predictor_starting_z"].notna().sum() >= min_n:
            specs["sex_predictor_start_plus_predictor"] = (
                f"outcome_z ~ C({sex_col}, Treatment(reference='M')) "
                "+ predictor_starting_z + predictor_z"
            )
        if (
            block[["starting_z", "predictor_starting_z"]]
            .dropna().shape[0] >= min_n
        ):
            specs["sex_both_starts_plus_predictor"] = (
                f"outcome_z ~ C({sex_col}, Treatment(reference='M')) "
                "+ starting_z + predictor_starting_z + predictor_z"
            )
        for model_name, formula in specs.items():
            model_data = block.dropna(
                subset=[
                    c for c in ["starting_z", "predictor_starting_z"]
                    if c in formula
                ]
            )
            fitted = smf.ols(formula, data=model_data).fit(cov_type="HC3")
            ci = fitted.conf_int().loc["predictor_z"]
            record = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
            record.update({
                "model_name": model_name,
                "estimate": fitted.params["predictor_z"],
                "ci_low": ci.iloc[0],
                "ci_high": ci.iloc[1],
                "p_value": fitted.pvalues["predictor_z"],
                "n": int(fitted.nobs),
                "adj_r_squared": fitted.rsquared_adj,
                "aic": fitted.aic,
                "formula": formula,
                "covariance_type": "HC3",
            })
            rows.append(record)
    models = pd.DataFrame(rows)
    if models.empty:
        return {"analysis": data, "models": models, "screen": models.copy()}
    key_cols = list(group_cols)
    screen_rows = []
    for keys, block in models.groupby(key_cols, observed=True):
        record = dict(zip(key_cols, keys if isinstance(keys, tuple) else (keys,)))
        for model_name in models["model_name"].unique():
            match = block.loc[block["model_name"].eq(model_name)]
            if match.empty:
                continue
            row = match.iloc[0]
            for field in ["estimate", "ci_low", "ci_high", "p_value", "n", "adj_r_squared"]:
                record[f"{field}_{model_name}"] = row[field]
        screen_rows.append(record)
    screen = pd.DataFrame(screen_rows)
    for model_name in models["model_name"].unique():
        p_column = f"p_value_{model_name}"
        fdr_column = f"fdr_p_{model_name}"
        flag_column = f"{model_name}_fdr_significant"
        screen[fdr_column] = np.nan
        mask = screen[p_column].notna()
        if mask.any():
            screen.loc[mask, fdr_column] = multipletests(
                screen.loc[mask, p_column], method="fdr_bh"
            )[1]
        screen[flag_column] = screen[fdr_column].lt(0.05)
    add_complete_ancova_bh(screen, predictor_model="predictor_only",
                          complete_model="sex_both_starts_plus_predictor")
    return {"analysis": data, "models": models, "screen": screen}


def run_stacked_doublet_emg_audit(
    data: pd.DataFrame,
    *,
    predictor_col: str = "predictor_value",
    predictor_start_col: str = "predictor_start",
    outcome_col: str = "terminal_doublet_change",
    doublet_start_col: str = "second_last_doublet",
    predictor_id_col: str = "predictor_id",
    predictor_label_col: str = "predictor_label",
    participant_col: str = "participant_id",
    doublet_type_col: str = "doublet_type",
    sex_col: str = "sex",
    min_participants: int = 16,
) -> dict:
    """Compare terminal EMG slopes for Db10 and Db100 in stacked mixed models."""
    from scipy.stats import norm
    import warnings

    required = {
        predictor_col, predictor_start_col, outcome_col, doublet_start_col,
        predictor_id_col, predictor_label_col, participant_col,
        doublet_type_col, sex_col,
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise KeyError(f"Stacked doublet audit is missing columns: {missing}")

    model_specs = {
        "predictor_only": (
            "outcome_z ~ C(doublet_type, Treatment(reference='Db10')) "
            "* predictor_z"
        ),
        "sex_adjusted": (
            "outcome_z ~ C(doublet_type, Treatment(reference='Db10')) "
            "* (predictor_z + C(sex, Treatment(reference='M')))"
        ),
        "doublet_start_adjusted": (
            "outcome_z ~ C(doublet_type, Treatment(reference='Db10')) "
            "* (predictor_z + doublet_start_z + "
            "C(sex, Treatment(reference='M')))"
        ),
        "predictor_start_adjusted": (
            "outcome_z ~ C(doublet_type, Treatment(reference='Db10')) "
            "* (predictor_z + predictor_start_z + "
            "C(sex, Treatment(reference='M')))"
        ),
        "both_starts_adjusted": (
            "outcome_z ~ C(doublet_type, Treatment(reference='Db10')) "
            "* (predictor_z + doublet_start_z + predictor_start_z + "
            "C(sex, Treatment(reference='M')))"
        ),
    }
    model_labels = {
        "predictor_only": "EMG predictor only",
        "sex_adjusted": "+ Sex",
        "doublet_start_adjusted": "+ Sex + Second Last doublet torque",
        "predictor_start_adjusted": "+ Sex + starting EMG magnitude",
        "both_starts_adjusted": "+ Sex + both starting magnitudes",
    }
    interaction_term = (
        "C(doublet_type, Treatment(reference='Db10'))[T.Db100]:predictor_z"
    )

    def linear_combination(fitted, terms):
        weights = pd.Series(0.0, index=fitted.params.index)
        for term, weight in terms.items():
            if term not in weights:
                return dict(estimate=np.nan, ci_low=np.nan, ci_high=np.nan,
                            p_value=np.nan)
            weights.loc[term] = weight
        estimate = float(weights @ fitted.params)
        variance = float(weights @ fitted.cov_params() @ weights)
        se = np.sqrt(max(variance, 0.0))
        p_value = 2 * norm.sf(abs(estimate / se)) if se > 0 else np.nan
        return dict(
            estimate=estimate,
            ci_low=estimate - 1.96 * se,
            ci_high=estimate + 1.96 * se,
            p_value=p_value,
        )

    analysis_frames = []
    summary_rows = []
    coefficient_rows = []
    fitted_models = {}
    for predictor_id, panel in data.groupby(predictor_id_col, observed=True):
        panel = panel.copy()
        predictor_label = panel[predictor_label_col].iloc[0]
        for source, target, groups in [
            (outcome_col, "outcome_z", [doublet_type_col]),
            (doublet_start_col, "doublet_start_z", [doublet_type_col]),
            (predictor_col, "predictor_z", []),
            (predictor_start_col, "predictor_start_z", []),
        ]:
            if groups:
                panel[target] = panel.groupby(groups, observed=True)[source].transform(_z_score)
            else:
                panel[target] = _z_score(panel[source])
        model_data = panel.dropna(subset=[
            participant_col, doublet_type_col, sex_col, "outcome_z",
            "doublet_start_z", "predictor_z", "predictor_start_z",
        ]).copy()
        if (
            model_data[participant_col].nunique() < min_participants
            or model_data[doublet_type_col].nunique() != 2
        ):
            continue
        analysis_frames.append(model_data)
        for model_name, formula in model_specs.items():
            mixed = smf.mixedlm(
                formula, data=model_data,
                groups=model_data[participant_col], re_formula="1",
            )
            fitted = None
            optimizer = None
            warning_messages = []
            for method in ("lbfgs", "powell"):
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        candidate = mixed.fit(reml=False, method=method, disp=False)
                    if candidate.converged:
                        fitted = candidate
                        optimizer = method
                        warning_messages = sorted({str(x.message) for x in caught})
                        break
                except Exception as error:
                    warning_messages.append(str(error))
            if fitted is None:
                continue
            fitted_models[(predictor_id, model_name)] = fitted
            confidence = fitted.conf_int()
            db10 = linear_combination(fitted, {"predictor_z": 1.0})
            db100 = linear_combination(
                fitted, {"predictor_z": 1.0, interaction_term: 1.0}
            )
            difference = linear_combination(fitted, {interaction_term: 1.0})
            random_variance = float(np.asarray(fitted.cov_re)[0, 0])
            residual_variance = float(fitted.scale)
            total_variance = random_variance + residual_variance
            metadata = {
                "predictor_id": predictor_id,
                "predictor_label": predictor_label,
                "model_name": model_name,
                "model_label": model_labels[model_name],
                "n_participants": int(model_data[participant_col].nunique()),
                "n_observations": int(fitted.nobs),
                "formula": formula,
                "optimizer_used": optimizer,
                "converged": bool(fitted.converged),
                "random_intercept_variance": random_variance,
                "residual_variance": residual_variance,
                "random_intercept_icc": (
                    random_variance / total_variance if total_variance > 0 else np.nan
                ),
                "singular_fit": bool(
                    random_variance <= max(1e-8, 1e-6 * residual_variance)
                ),
                "warning_messages": " | ".join(warning_messages),
                "aic": fitted.aic,
                "bic": fitted.bic,
            }
            summary_rows.append({
                **metadata,
                "db10_estimate": db10["estimate"],
                "db10_ci_low": db10["ci_low"],
                "db10_ci_high": db10["ci_high"],
                "db10_p_value": db10["p_value"],
                "db100_estimate": db100["estimate"],
                "db100_ci_low": db100["ci_low"],
                "db100_ci_high": db100["ci_high"],
                "db100_p_value": db100["p_value"],
                "db100_minus_db10_estimate": difference["estimate"],
                "db100_minus_db10_ci_low": difference["ci_low"],
                "db100_minus_db10_ci_high": difference["ci_high"],
                "db100_minus_db10_p_value": difference["p_value"],
            })
            for term in fitted.params.index:
                if term in {"Intercept", "Group Var"}:
                    continue
                coefficient_rows.append({
                    **metadata, "term": term,
                    "estimate": fitted.params[term],
                    "ci_low": confidence.loc[term, 0],
                    "ci_high": confidence.loc[term, 1],
                    "p_value": fitted.pvalues[term],
                })

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary["interaction_fdr_p"] = np.nan
        for _, index in summary.groupby("model_name", observed=True).groups.items():
            valid = summary.loc[index, "db100_minus_db10_p_value"].dropna().index
            if len(valid):
                summary.loc[valid, "interaction_fdr_p"] = multipletests(
                    summary.loc[valid, "db100_minus_db10_p_value"],
                    method="fdr_bh",
                )[1]
        summary["interaction_fdr_significant"] = summary["interaction_fdr_p"].lt(0.05)
    return {
        "analysis": pd.concat(analysis_frames, ignore_index=True)
        if analysis_frames else pd.DataFrame(),
        "summary": summary,
        "coefficients": pd.DataFrame(coefficient_rows),
        "fitted_models": fitted_models,
        "model_labels": model_labels,
    }


def run_psd_mwave_sensitivity_audit(
    data: pd.DataFrame,
    *,
    output_dir: str | Path,
    family_label: str,
    group_cols: Sequence[str] = (
        "torque_outcome", "stream", "variable_clean", "contrast",
    ),
    min_n: int = 16,
) -> dict[str, pd.DataFrame]:
    """Test focused PSD associations after matched proximal M-wave adjustment.

    All model stages use one complete-case sample within a predictor/outcome
    panel. The M-wave-adjusted model tests independence from the excitability-
    related response; the interaction model tests effect modification.
    """
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    required = {
        "participant_id", "sex", "outcome_value", "predictor_value",
        "predictor_starting_magnitude", "body_mass_kg", "fresh_torque",
        "second_last_torque", "mwave_change", "mwave_starting_magnitude",
        *group_cols,
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise KeyError(f"PSD/M-wave sensitivity input is missing: {missing}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    analysis = data.copy()
    model_rows = []
    screen_rows = []
    model_order = [
        "predictor_only", "sex_adjusted", "force_state",
        "mwave_adjusted", "mwave_interaction",
    ]

    for keys, panel in analysis.groupby(
        list(group_cols), observed=True, dropna=False
    ):
        metadata = dict(zip(
            group_cols, keys if isinstance(keys, tuple) else (keys,)
        ))
        panel = panel.copy()
        numeric_map = {
            "outcome_value": "outcome_z",
            "predictor_value": "predictor_z",
            "predictor_starting_magnitude": "predictor_start_z",
            "body_mass_kg": "body_mass_z",
            "fresh_torque": "fresh_torque_z",
            "second_last_torque": "second_last_torque_z",
            "mwave_change": "mwave_change_z",
            "mwave_starting_magnitude": "mwave_start_z",
        }
        for source, target in numeric_map.items():
            panel[target] = _z_score(panel[source])
        complete_columns = [
            "participant_id", "sex", *numeric_map.values(),
        ]
        model_data = panel.dropna(subset=complete_columns).copy()
        if (
            len(model_data) < min_n
            or model_data["outcome_z"].nunique() < 2
            or model_data["predictor_z"].nunique() < 2
            or model_data["mwave_change_z"].nunique() < 2
            or model_data["sex"].nunique() < 2
        ):
            continue

        force_terms = (
            "C(sex, Treatment(reference='M')) + body_mass_z + "
            "fresh_torque_z + second_last_torque_z + predictor_start_z"
        )
        specifications = {
            "predictor_only": "outcome_z ~ predictor_z",
            "sex_adjusted": (
                "outcome_z ~ C(sex, Treatment(reference='M')) + predictor_z"
            ),
            "force_state": f"outcome_z ~ {force_terms} + predictor_z",
            "mwave_adjusted": (
                f"outcome_z ~ {force_terms} + mwave_start_z + "
                "mwave_change_z + predictor_z"
            ),
            "mwave_interaction": (
                f"outcome_z ~ {force_terms} + mwave_start_z + "
                "predictor_z * mwave_change_z"
            ),
        }
        fitted_models = {}
        for model_name in model_order:
            formula = specifications[model_name]
            ordinary = smf.ols(formula, data=model_data).fit()
            fitted = smf.ols(formula, data=model_data).fit(cov_type="HC3")
            fitted_models[model_name] = fitted
            exog = ordinary.model.exog
            exog_names = ordinary.model.exog_names
            vif_values = []
            for index, name in enumerate(exog_names):
                if name == "Intercept":
                    continue
                try:
                    vif_values.append(float(variance_inflation_factor(exog, index)))
                except (ValueError, np.linalg.LinAlgError, ZeroDivisionError):
                    vif_values.append(np.nan)
            cooks = ordinary.get_influence().cooks_distance[0]
            max_index = int(np.nanargmax(cooks)) if len(cooks) else 0
            influential_id = model_data.iloc[max_index]["participant_id"]
            reduced = model_data.drop(model_data.index[max_index])
            reduced_fit = smf.ols(formula, data=reduced).fit(cov_type="HC3")
            interaction_term = "predictor_z:mwave_change_z"
            focal_terms = ["predictor_z", "mwave_change_z"]
            if interaction_term in fitted.params.index:
                focal_terms.append(interaction_term)
            for term in focal_terms:
                if term not in fitted.params.index:
                    continue
                ci = fitted.conf_int().loc[term]
                model_rows.append({
                    **metadata,
                    "family_label": family_label,
                    "model_name": model_name,
                    "term": term,
                    "estimate": fitted.params[term],
                    "ci_low": ci.iloc[0],
                    "ci_high": ci.iloc[1],
                    "p_value": fitted.pvalues[term],
                    "n": int(fitted.nobs),
                    "adj_r_squared": fitted.rsquared_adj,
                    "aic": fitted.aic,
                    "condition_number": ordinary.condition_number,
                    "max_vif": np.nanmax(vif_values) if vif_values else np.nan,
                    "max_cooks_distance": float(cooks[max_index]),
                    "most_influential_participant": influential_id,
                    "leave_one_out_estimate": reduced_fit.params.get(term, np.nan),
                    "leave_one_out_p_value": reduced_fit.pvalues.get(term, np.nan),
                    "formula": formula,
                    "covariance_type": "HC3",
                })

        record = dict(metadata)
        for model_name in model_order:
            fitted = fitted_models[model_name]
            term = (
                "predictor_z:mwave_change_z"
                if model_name == "mwave_interaction"
                else "predictor_z"
            )
            ci = fitted.conf_int().loc[term]
            record.update({
                f"estimate_{model_name}": fitted.params[term],
                f"ci_low_{model_name}": ci.iloc[0],
                f"ci_high_{model_name}": ci.iloc[1],
                f"p_value_{model_name}": fitted.pvalues[term],
                f"adj_r_squared_{model_name}": fitted.rsquared_adj,
                f"n_{model_name}": int(fitted.nobs),
            })
        adjusted = fitted_models["mwave_adjusted"]
        mwave_ci = adjusted.conf_int().loc["mwave_change_z"]
        record.update({
            "estimate_mwave_change_adjusted": adjusted.params["mwave_change_z"],
            "ci_low_mwave_change_adjusted": mwave_ci.iloc[0],
            "ci_high_mwave_change_adjusted": mwave_ci.iloc[1],
            "p_value_mwave_change_adjusted": adjusted.pvalues["mwave_change_z"],
            "incremental_adj_r_squared_mwave": (
                adjusted.rsquared_adj
                - fitted_models["force_state"].rsquared_adj
            ),
        })
        before = fitted_models["force_state"].params["predictor_z"]
        after = adjusted.params["predictor_z"]
        record["predictor_magnitude_change_pct_after_mwave"] = (
            100.0 * (abs(after) - abs(before)) / abs(before)
            if before != 0 else np.nan
        )
        diagnostic = pd.DataFrame(model_rows)
        diagnostic = diagnostic.loc[
            diagnostic["model_name"].eq("mwave_interaction")
            & diagnostic["term"].eq("predictor_z:mwave_change_z")
        ]
        for column in [
            "condition_number", "max_vif", "max_cooks_distance",
            "most_influential_participant", "leave_one_out_estimate",
            "leave_one_out_p_value",
        ]:
            record[column] = diagnostic.iloc[-1][column]
        screen_rows.append(record)

    models = pd.DataFrame(model_rows)
    screen = pd.DataFrame(screen_rows)
    if not screen.empty:
        for p_column, fdr_column in [
            ("p_value_mwave_adjusted", "fdr_p_mwave_adjusted"),
            ("p_value_mwave_interaction", "fdr_p_mwave_interaction"),
        ]:
            screen[fdr_column] = np.nan
            valid = screen[p_column].dropna().index
            if len(valid):
                screen.loc[valid, fdr_column] = multipletests(
                    screen.loc[valid, p_column], method="fdr_bh"
                )[1]
        add_complete_ancova_bh(screen, predictor_model="predictor_only", complete_model="mwave_adjusted")
        screen["persists_after_mwave_adjustment"] = (
            screen["p_value_mwave_adjusted"] < 0.05
        )
        screen["mwave_adjusted_fdr_significant"] = (
            screen["fdr_p_mwave_adjusted"] < 0.05
        )
        screen["interaction_fdr_significant"] = (
            screen["fdr_p_mwave_interaction"] < 0.05
        )
        screen["predictor_direction_stable_after_mwave"] = (
            np.sign(screen["estimate_force_state"])
            == np.sign(screen["estimate_mwave_adjusted"])
        )

    analysis.to_csv(output_dir / "analysis_input.csv", index=False)
    models.to_csv(output_dir / "full_hc3_coefficient_audit.csv", index=False)
    screen.to_csv(output_dir / "psd_mwave_sensitivity_screen.csv", index=False)
    return {"analysis": analysis, "models": models, "screen": screen}


def build_psd_mwave_reporting_tables(
    results: Mapping[str, pd.DataFrame],
    *,
    group_cols: Sequence[str] = (
        "torque_outcome", "stream", "variable_clean", "contrast",
    ),
) -> dict[str, pd.DataFrame]:
    """Separate PSD/M-wave covariate sensitivity from moderation results."""
    screen = results["screen"].copy()
    models = results["models"].copy()
    covariate_columns = [
        *group_cols,
        "estimate_predictor_only", "ci_low_predictor_only",
        "ci_high_predictor_only", "p_value_predictor_only",
        "adj_r_squared_predictor_only",
        "estimate_sex_adjusted", "ci_low_sex_adjusted",
        "ci_high_sex_adjusted", "p_value_sex_adjusted",
        "adj_r_squared_sex_adjusted",
        "estimate_force_state", "ci_low_force_state", "ci_high_force_state",
        "p_value_force_state", "adj_r_squared_force_state",
        "estimate_mwave_adjusted", "ci_low_mwave_adjusted",
        "ci_high_mwave_adjusted", "p_value_mwave_adjusted",
        "fdr_p_mwave_adjusted", "adj_r_squared_mwave_adjusted",
        "predictor_magnitude_change_pct_after_mwave",
        "estimate_mwave_change_adjusted", "ci_low_mwave_change_adjusted",
        "ci_high_mwave_change_adjusted", "p_value_mwave_change_adjusted",
        "incremental_adj_r_squared_mwave", "n_mwave_adjusted",
        "persists_after_mwave_adjustment",
        "mwave_adjusted_fdr_significant",
        "predictor_direction_stable_after_mwave",
    ]
    covariate = screen[[
        column for column in covariate_columns if column in screen.columns
    ]].copy()

    interaction_models = models.loc[
        models["model_name"].eq("mwave_interaction")
        & models["term"].isin([
            "predictor_z", "mwave_change_z",
            "predictor_z:mwave_change_z",
        ])
    ].copy()
    value_columns = ["estimate", "ci_low", "ci_high", "p_value"]
    interaction_wide = interaction_models.pivot_table(
        index=list(group_cols), columns="term", values=value_columns,
        aggfunc="first", observed=True,
    )
    interaction_wide.columns = [
        f"{field}_{'interaction' if term == 'predictor_z:mwave_change_z' else term}"
        for field, term in interaction_wide.columns
    ]
    interaction_wide = interaction_wide.reset_index()
    interaction_columns = [
        *group_cols, "fdr_p_mwave_interaction",
        "adj_r_squared_mwave_interaction", "n_mwave_interaction",
        "interaction_fdr_significant", "max_vif", "condition_number",
        "max_cooks_distance", "most_influential_participant",
        "leave_one_out_estimate", "leave_one_out_p_value",
    ]
    interaction = interaction_wide.merge(
        screen[[
            column for column in interaction_columns if column in screen.columns
        ]],
        on=list(group_cols), how="left", validate="one_to_one",
    )
    preferred_order = [
        *group_cols,
        "estimate_predictor_z", "ci_low_predictor_z",
        "ci_high_predictor_z", "p_value_predictor_z",
        "estimate_mwave_change_z", "ci_low_mwave_change_z",
        "ci_high_mwave_change_z", "p_value_mwave_change_z",
        "estimate_interaction", "ci_low_interaction", "ci_high_interaction",
        "p_value_interaction", "fdr_p_mwave_interaction",
        "adj_r_squared_mwave_interaction", "n_mwave_interaction",
        "interaction_fdr_significant", "max_vif", "condition_number",
        "max_cooks_distance", "most_influential_participant",
        "leave_one_out_estimate", "leave_one_out_p_value",
    ]
    interaction = interaction[[
        column for column in preferred_order if column in interaction.columns
    ]]
    return {"covariate": covariate, "interaction": interaction}
