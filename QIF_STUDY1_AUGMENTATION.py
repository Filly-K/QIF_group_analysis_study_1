"""Optional Study 2 placebo augmentation for Study 1 analyses."""
from pathlib import Path
import numpy as np
import pandas as pd

from QIF_STUDY1_EMG_DERIVED import build_emg_component_features
from QIF_STUDY1_EMG_MVC_DERIVED import build_emg_mvc_features
from QIF_STUDY1_MVDC_DERIVED import build_mvdc_features
from QIF_STUDY1_MVIC_DERIVED import build_mvic_features
from QIF_STUDY1_NMA_TORQUE_DERIVED import build_nma_torque_features
from QIF_STUDY1_PHENOTYPE import build_phenotype_features
from QIF_STUDY1_TORQUE_DERIVED import build_torque_features

VALID_ANALYSIS_SOURCES = {"study1_primary", "study1_plus_study2_placebo"}
STUDY2_PLACEBO_PARTICIPANTS = {"ID9": 27, "ID17": 28}


def _read(path):
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp1252")


def _metadata(metadata_csv, code, analysis_id):
    table = _read(metadata_csv)
    numeric_id = int(code.removeprefix("ID"))
    rows = table[pd.to_numeric(table["ID"], errors="coerce").eq(numeric_id)]
    if len(rows) != 1:
        raise ValueError(f"Expected one metadata row for {code}; found {len(rows)}")
    row = rows.iloc[0]
    height = pd.to_numeric(row["Height"], errors="coerce")
    if pd.notna(height) and height < 3:
        height *= 100
    return {
        "visit": "V_X", "name_code": code, "sex": str(row["Sex"]).strip().upper(),
        "age": np.nan, "height": height,
        "weight": pd.to_numeric(row["Weight"], errors="coerce"),
        "background type": np.nan, "analysis_id": analysis_id,
        "source_study": "Study 2", "source_participant_id": code,
        "source_visit": "V_X", "source_condition": "Placebo",
    }


def _attach(table, metadata):
    out = table.copy()
    for column, value in metadata.items():
        out[column] = value
    return out


def _target(directory, relative, metadata, keep=None):
    out = _read(directory / relative)
    if keep is not None:
        out = out[[column for column in keep if column in out.columns]].copy()
    return _attach(out, metadata)


def _ft_mean(directory, metadata):
    table = _read(directory / "UT" / "FT_PRE_results.csv")
    table = table[table["Stage"].astype(str).str.upper().eq("PRE")].copy()
    numeric = table.select_dtypes(include=[np.number]).columns
    mean_row = {column: np.nan for column in table.columns}
    mean_row.update(table[numeric].mean().to_dict())
    mean_row.update({"Stage": "PRE", "Replicate": "MEAN", "Onset_Method": "mean_of_reps"})
    return _attach(pd.concat([table, pd.DataFrame([mean_row])], ignore_index=True), metadata)


def _ft_best(directory, metadata):
    table = _read(directory / "UT" / "FT_Stage_Comparison.csv")
    selected = table[
        table["Stage"].astype(str).str.upper().eq("PRE")
        & table["Method"].astype(str).str.lower().eq("best")
    ].copy()
    if len(selected) != 1:
        raise ValueError(f"Expected one PRE/best row for {directory.name}; found {len(selected)}")
    return _attach(selected, metadata)


def _build_participant(directory, metadata, total_columns):
    total = _target(
        directory, r"fatigue\QIF_total_torque_results_WITH_LM_norm.csv",
        metadata, keep=total_columns,
    )
    total_summary = (
        total[total["Set"].astype(str).str.upper().eq("TOTAL")].copy()
        if "Set" in total else total.copy()
    )
    dfs = {
        "MERGED_FT_UT_results_with_mean_SUMMARY": _ft_mean(directory, metadata),
        "MERGED_FT_UT_best_replicate_results": _ft_best(directory, metadata),
        "MERGED_QIF_total_torque_results_norm": total,
        "MERGED_QIF_total_torque_results_norm_SUMMARY": total_summary,
        "MERGED_QIF_target_torque_results": _target(directory, r"fatigue\QIF_target_torque_results.csv", metadata),
        "MERGED_QIF_MVDC_results": _target(directory, r"MVDC\QIF_MVDC_results.csv", metadata),
        "MERGED_QIF_MVIC_results_full": _target(directory, r"MVIC\QIF_MVIC_results_full.csv", metadata),
        "MERGED_UT_results_full": _target(directory, r"UT\UT_results_full.csv", metadata),
        "MERGED_QIF_db_10_db_100_results": _target(directory, r"ITT\QIF_db_10_db_100_results.csv", metadata),
        "MERGED_QIF_Qtp_results": _target(directory, r"UT vs Qtp\QIF_Qtp_results.csv", metadata),
        "MERGED_QIF_MVDC_EMG_RMS_results_full": _target(
            directory,
            Path("fatigue") / f"{metadata['name_code']}_X_QIF_MVDC_EMG_RMS_results_full.csv",
            metadata,
        ),
        "MERGED_QIF_MVIC_EMG_RMS_stim_results_full": _target(
            directory,
            Path("fatigue") / f"{metadata['name_code']}_X_QIF_MVIC_EMG_RMS_results_full.csv",
            metadata,
        ),
        "MERGED_QIF_EMG_RMS_extension_sets_results": _target(
            directory,
            Path("fatigue") / "QIF_EMG_RMS_extension_sets_results.csv",
            metadata,
        ),
        "MERGED_QIF_EMG_RMS_extension_sets_normalised_results": _target(
            directory,
            Path("fatigue") / "QIF_EMG_RMS_extension_sets_normalised_results.csv",
            metadata,
        ),
        "MERGED_qif_emg_integral_auc_drift_summary": _target(
            directory,
            Path("fatigue") / "qif_emg_integral_auc_drift_summary.csv",
            metadata,
        ),
        "MERGED_QIF_EMG_PSD_results": _target(
            directory,
            Path("fatigue") / "QIF_EMG_PSD_results.csv",
            metadata,
        ),
        "MERGED_QIF_psd_drift_analysis": _target(
            directory,
            Path("fatigue") / "QIF_psd_drift_analysis.csv",
            metadata,
        ),
    }
    phenotype = build_phenotype_features(dfs, include_mwave=False)
    torque = build_torque_features(
        dfs, include_total_summary=True, include_mvdc_normalised_summary=True,
        include_mvdc_set_matched_total_summary=True,
        include_mvdc_residual_torque_capacity_total_summary=True,
        include_completion_summary=True, include_total_sets=False,
        include_target_sets=False,
    )
    _, mvdc = build_mvdc_features(dfs)
    _, mvic = build_mvic_features(dfs)
    _, nma = build_nma_torque_features(dfs)
    _, emg_mvdc = build_emg_mvc_features(
        dfs,
        "QIF_MVDC_EMG_RMS",
        variables=["MVDC Max_Mean Bipolar RMS (mV)"],
        include_raw_sets=False,
    )
    _, emg_mvic = build_emg_mvc_features(
        dfs,
        "QIF_MVIC_EMG_RMS",
        variables=["Max_Mean Bipolar RMS (mV)"],
        include_raw_sets=False,
    )
    emg_rms_drift = build_emg_component_features(
        dfs, "QIF_EMG_RMS_DRIFT", channels=["Bipolar"]
    )
    emg_rms_levels = build_emg_component_features(
        dfs, "QIF_EMG_RMS_LEVELS", channels=["Bipolar"]
    )
    emg_rms_normalised_drift = build_emg_component_features(
        dfs, "QIF_EMG_RMS_NORMALISED_DRIFT", channels=["Bipolar"]
    )
    emg_rms_normalised_levels = build_emg_component_features(
        dfs, "QIF_EMG_RMS_NORMALISED_LEVELS", channels=["Bipolar"]
    )
    emg_auc_drift = build_emg_component_features(
        dfs, "QIF_EMG_AUC_DRIFT", channels=["Bipolar"]
    )
    emg_auc_levels = build_emg_component_features(
        dfs, "QIF_EMG_AUC_LEVELS", channels=["Bipolar"]
    )
    emg_psd_drift = build_emg_component_features(
        dfs, "QIF_EMG_PSD_DRIFT", channels=["Bipolar"]
    )
    emg_psd_levels = build_emg_component_features(
        dfs, "QIF_EMG_PSD_LEVELS", channels=["Bipolar"]
    )
    return {
        "phenotype_long": phenotype,
        "torque_long": torque,
        "mvdc_long": mvdc,
        "mvic_long": mvic,
        "nma_long": nma,
        "emg_mvdc_long": emg_mvdc,
        "emg_mvic_long": emg_mvic,
        "emg_rms_drift_long": emg_rms_drift,
        "emg_rms_levels_long": emg_rms_levels,
        "emg_rms_normalised_drift_long": emg_rms_normalised_drift,
        "emg_rms_normalised_levels_long": emg_rms_normalised_levels,
        "emg_auc_drift_long": emg_auc_drift,
        "emg_auc_levels_long": emg_auc_levels,
        "emg_psd_drift_long": emg_psd_drift,
        "emg_psd_levels_long": emg_psd_levels,
    }


def build_study2_placebo_augmentation(study2_data_root, study1_total_reference_csv):
    root = Path(study2_data_root)
    results = root / "V_X" / "results"
    total_columns = _read(Path(study1_total_reference_csv)).columns.tolist()
    participants, collected = [], {key: [] for key in
        [
            "phenotype_long",
            "torque_long",
            "mvdc_long",
            "mvic_long",
            "nma_long",
            "emg_mvdc_long",
            "emg_mvic_long",
            "emg_rms_drift_long",
            "emg_rms_levels_long",
            "emg_rms_normalised_drift_long",
            "emg_rms_normalised_levels_long",
            "emg_auc_drift_long",
            "emg_auc_levels_long",
            "emg_psd_drift_long",
            "emg_psd_levels_long",
        ]}
    for code, analysis_id in STUDY2_PLACEBO_PARTICIPANTS.items():
        metadata = _metadata(root / "QIF_participants.csv", code, analysis_id)
        participants.append({
            "ID": analysis_id, "participant_code": code, "name_code": code,
            "sex": metadata["sex"],
            "height": metadata["height"], "weight": metadata["weight"],
            "body_mass": metadata["weight"], "source_study": "Study 2",
            "source_participant_id": code, "source_visit": "V_X",
            "source_condition": "Placebo",
        })
        built = _build_participant(results / code, metadata, total_columns)
        for key, table in built.items():
            collected[key].append(table)
    output = {"participants": pd.DataFrame(participants)}
    output.update({key: pd.concat(tables, ignore_index=True, sort=False)
                   for key, tables in collected.items()})
    return output


def append_single_visit_features(primary_wide, external_long):
    if external_long.empty:
        return primary_wide.copy()
    metadata = [column for column in primary_wide.columns
                if column not in {"V1", "V2"} and column in external_long.columns]
    external = external_long[metadata + ["value"]].copy()
    external["value"] = pd.to_numeric(external["value"], errors="coerce")
    external = external.dropna(subset=["value"]).drop_duplicates(
        subset=["name_code", "feature_key"], keep="first"
    ).rename(columns={"value": "V1"})
    external["V2"] = np.nan
    for column in primary_wide.columns:
        if column not in external:
            external[column] = np.nan
    return pd.concat([primary_wide, external[primary_wide.columns]], ignore_index=True)


def append_fixed_twitch_groups(primary_groups, external_phenotype_wide, feature_key):
    external = external_phenotype_wide[
        external_phenotype_wide["feature_key"].astype(str).eq(str(feature_key))
        & external_phenotype_wide["name_code"].isin(STUDY2_PLACEBO_PARTICIPANTS)
    ].copy()
    if external.empty:
        return primary_groups.copy()
    external["V1"] = pd.to_numeric(external["V1"], errors="coerce")
    external["V2"] = pd.to_numeric(external["V2"], errors="coerce")
    external["visit_mean"] = external[["V1", "V2"]].mean(axis=1)
    external["visit_best"] = external[["V1", "V2"]].max(axis=1)
    external["phenotype_value"] = external["visit_mean"]
    template = primary_groups.iloc[0]
    lower, upper = float(template["twitch_cut_lower"]), float(template["twitch_cut_upper"])
    method = str(template["twitch_split_method"])
    if method == "median":
        external["twitch_phenotype"] = np.where(external["phenotype_value"] <= lower, "Fast", "Slow")
    else:
        external["twitch_phenotype"] = np.select(
            [external["phenotype_value"] <= lower, external["phenotype_value"] >= upper],
            ["Fast", "Slow"], default="Hybrid",
        )
    external["twitch_cut_lower"], external["twitch_cut_upper"] = lower, upper
    external["twitch_split_method"] = method
    external["middle_exclusion_pct"] = template.get("middle_exclusion_pct", np.nan)
    for column in primary_groups.columns:
        if column not in external:
            external[column] = np.nan
    return pd.concat([primary_groups, external[primary_groups.columns]], ignore_index=True)
