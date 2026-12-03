"""Precision-checked M-wave-normalised RMS reliability features."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import QIF_STUDY1_RELIABILITY as reliability
import QIF_STUDY1_MANUSCRIPT_EXPORTS as exports

def load_exports(data_root, phase):
    frames, stale = [], []
    for visit in ("V1", "V2"):
        paths = sorted((Path(data_root) / visit / "results").glob(
            f"*/fatigue/QIF_EMG_MWAVE_{phase}_extension_sets_drift.csv"))
        if not paths:
            raise FileNotFoundError(f"No {phase} exports for {visit}")
        for path in paths:
            frame = pd.read_csv(path)
            if "RMS Export Precision" not in frame or not frame["RMS Export Precision"].eq("full_precision_v1").all():
                stale.append(str(path))
                continue
            frame["visit"] = visit
            frame["name_code"] = path.parent.parent.name
            frames.append(frame)
    if stale:
        raise ValueError(f"{len(stale)} legacy rounded {phase} exports. Rerun individual "
                         "M-wave-normalised RMS exports for both visits with the updated "
                         "MOSTLY_QIF_EMG_RMS_DRIFT_3 module first. Example: " + stale[0])
    result = pd.concat(frames, ignore_index=True)
    if result.duplicated(["visit", "name_code", "Set"]).any():
        raise ValueError("Duplicate participant/visit/set rows")
    participants = pd.read_csv(Path(data_root) / "QIF_participants.csv")
    demographics = participants[["participant_code", "sex"]].rename(columns={"participant_code": "name_code"})
    result = result.merge(demographics, on="name_code", how="left", validate="many_to_one")
    if result["sex"].isna().any():
        raise ValueError("Missing participant sex metadata for selected-feature panels")
    return result

def build_features(frame, phase, component, channel):
    """Align on each metric's eligible sets; retain acquisition indices for audit."""
    prefix = f"M_WAVE_{phase} {channel} - "
    columns = [c for c in frame if c.startswith(prefix)]
    if component == "LEVELS":
        columns = [c for c in columns if c[len(prefix):] in ("Average Extension", "Max 0.2s")]
    elif component == "DRIFT":
        columns = [c for c in columns if re.fullmatch(r"(?:\u039410|\u0394Half) \((?:Mean|Max0\.2s)\)", c[len(prefix):])]
    else:
        raise ValueError("Expected DRIFT or LEVELS")
    if not columns:
        raise ValueError(f"No {phase}/{channel}/{component} columns")
    rows = []
    source = f"QIF_EMG_RMS_M_NORMALISED_{component}"
    for (visit, participant), group in frame.groupby(["visit", "name_code"]):
        group = group.set_index("Set").sort_index()
        sets = group.index.tolist()
        for column in columns:
            eligible = [s for s in sets if np.isfinite(group.at[s, column])]
            positions = ({"First QIF Set": eligible[0], "Second QIF Set": eligible[1],
                          "Second Last": eligible[-2], "Last": eligible[-1]}
                         if len(eligible) >= 2 else {})
            metric = column[len(prefix):]
            variable = f"M-wave {phase} {channel}"
            base = dict(visit=visit, name_code=participant, sex=group["sex"].iloc[0] if "sex" in group else None,
                        source_table=source, variable=variable, metric=metric, metric_label=metric)
            def append(label, value, kind, view, earlier=None, later=None):
                key = re.sub(r"[^A-Za-z0-9]+", "_", f"{source}_{phase}_{channel}_{metric}_{view}_{label}")
                rows.append(dict(base, feature_key=key, feature=f"{variable} | {label} | {metric}", value=value,
                                 feature_class=kind, contrast=label if kind == "contrast" else None, view=view,
                                 acquisition_set=earlier, acquisition_end_set=later,
                                 exported_last_set=sets[-1], eligible_set_count=len(eligible)))
            for set_id in sets:
                append(f"Set {set_id}", group.at[set_id, column], "ordinal", "arbitrary", set_id)
            for position, set_id in positions.items():
                append(position, group.at[set_id, column], "ordinal", "aligned", set_id)
            for label, earlier, later in reliability.SET_POSITION_CONTRASTS:
                if positions:
                    append(label, group.at[positions[later], column] - group.at[positions[earlier], column],
                           "contrast", "aligned", positions[earlier], positions[later])
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)

def analyse(long, n_boot=1000):
    stats, wide = reliability.reliability_from_long(long, n_boot=n_boot)
    metadata = long[["feature_key", "feature_class", "contrast", "view"]].drop_duplicates("feature_key")
    def restore(df):
        return df.drop(columns=["feature_class", "contrast", "view"], errors="ignore").merge(metadata, on="feature_key", how="left")
    stats, wide = restore(stats), restore(wide)
    stats = exports.classify_reliability_candidates(stats, secondary_max_cv_pct=100)
    stats.loc[stats["icc_mixed_absolute_single"].isna(), "candidate_tier"] = "not_estimable"
    return stats, wide
