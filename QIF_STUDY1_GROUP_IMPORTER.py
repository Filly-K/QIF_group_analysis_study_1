"""Explicit Study 1 QIF group importer.

This module treats ``Study_1_group_merge_targets.xlsx`` as the source of truth.
It loads only the target CSV files listed in the manifest, keeps only the
requested analysis columns plus identifiers, and creates visit-labelled group
dataframes for downstream reliability and sex-specific analyses.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd


DEFAULT_STUDY1_BASE = Path(os.environ.get("QIF_STUDY1_ROOT", "."))
# Legacy aliases retained for notebook compatibility, without private paths.
DEFAULT_STUDY1_ROOTS = dict.fromkeys(
    ("local", "Legion", "Griffith"), DEFAULT_STUDY1_BASE
)

VISITS = ("V1", "V2")

IDENTIFIER_COLUMNS = [
    "visit",
    "name_code",
    "sex",
    "age",
    "height",
    "weight",
    "background type",
    "source_csv",
    "source_file",
    "source_row",
]

COMMON_ROW_KEYS = [
    "MVIC Set",
    "MVDC Set",
    "Set",
    "Replicate",
    "Metric",
    "signal",
    "set_idx",
]

# Columns required for derived group-level corrections even when an older
# merge manifest did not explicitly request them.
SUPPLEMENTAL_IMPORT_COLUMNS = {
    "QIF_MVIC_results_full": ["Onset Torque (Nm)"],
}

RULE_MARKERS = (
    "extract",
    "bottom row",
    "cannot be merged",
    "mixed",
)


@dataclass(frozen=True)
class Study1Paths:
    machine: Optional[str]
    study_root: Path
    data_root: Path
    group_root: Path
    group_data: Path
    group_results: Path
    group_stats: Path
    group_tables: Path
    group_figures: Path
    manifest_xlsx: Path
    participants_csv: Path
    import_output_dir: Path

    def as_dict(self) -> dict:
        """Return Study 2-style string paths for notebook-friendly aliases."""
        return {
            "machine": self.machine,
            "study_root": str(self.study_root),
            "base_path": str(self.data_root),
            "data_root": str(self.data_root),
            "group_root": str(self.group_root),
            "group_data": str(self.group_data),
            "group_results": str(self.group_results),
            "group_stats": str(self.group_stats),
            "group_tables": str(self.group_tables),
            "group_figures": str(self.group_figures),
            "manifest_xlsx": str(self.manifest_xlsx),
            "participants_csv": str(self.participants_csv),
            "import_output_dir": str(self.import_output_dir),
        }

    def __getitem__(self, key: str):
        return self.as_dict()[key]


def get_study1_group_paths(
    *,
    machine: Optional[str] = "local",
    study_root: Optional[str | Path] = None,
    import_output_dir: Optional[str | Path] = None,
    make_dirs: bool = True,
) -> Study1Paths:
    """Return canonical Study 1 group-analysis paths."""
    if study_root is None:
        if machine not in DEFAULT_STUDY1_ROOTS:
            raise ValueError(
                f"Unknown machine '{machine}'. "
                f"Use one of: {list(DEFAULT_STUDY1_ROOTS.keys())}, "
                "or provide study_root explicitly."
            )
        root = DEFAULT_STUDY1_ROOTS[machine]
    else:
        root = Path(study_root)

    data_root = root / "data"
    group_root = data_root / "group"
    group_data = group_root / "group_data"
    group_results = group_data / "explicit_imports"
    group_stats = group_root / "group_stats"
    group_tables = group_root / "tables"
    group_figures = group_root / "figures"
    import_dir = Path(import_output_dir) if import_output_dir is not None else group_results

    if make_dirs:
        for output_path in [group_data, group_results, group_stats, group_tables, group_figures, import_dir]:
            output_path.mkdir(parents=True, exist_ok=True)

    return Study1Paths(
        machine=machine,
        study_root=root,
        data_root=data_root,
        group_root=group_root,
        group_data=group_data,
        group_results=group_results,
        group_stats=group_stats,
        group_tables=group_tables,
        group_figures=group_figures,
        manifest_xlsx=group_root / "Study_1_group_merge_targets.xlsx",
        participants_csv=data_root / "QIF_participants.csv",
        import_output_dir=import_dir,
    )


def repair_mojibake(value):
    """Repair common Excel/encoding mojibake without touching normal strings."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return text

    replacements = {
        "â\u20ac\u2020": "\u2020",
        "â\u2020\u2019": "\u2192",
        "Î\u201d": "\u0394",
        "Î\u00b1": "\u03b1",
        "Â±": "\u00b1",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)

    try:
        repaired = text.encode("latin1").decode("utf-8")
    except UnicodeError:
        repaired = text

    score_chars = ("\u2192", "\u0394", "\u03b1", "\u00b1")
    if any(char in repaired for char in score_chars):
        return repaired.strip()
    return text


def _clean_folder(value: str) -> str:
    folder = str(repair_mojibake(value)).strip()
    return folder.strip("\\/ ")


def _clean_csv_name(value: str) -> str:
    name = str(repair_mojibake(value)).strip()
    return name[:-4] if name.lower().endswith(".csv") else name


def _is_rule_or_note(value: str) -> bool:
    lowered = value.lower()
    if "(" in lowered and ")" in lowered and any(marker in lowered for marker in RULE_MARKERS):
        return True
    return lowered.startswith("note:")


def _manifest_column_name(value: str) -> Optional[str]:
    """Convert annotated manifest labels to the actual CSV column name."""
    text = repair_mojibake(value)
    for column in COMMON_ROW_KEYS:
        if text == column or text.startswith(f"{column} ("):
            return column
    return None


def read_merge_manifest(xlsx_path: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Parse the manifest workbook into target-level and requested-item tables."""
    raw = pd.read_excel(xlsx_path, header=None, dtype=object)
    target_rows: List[dict] = []
    item_rows: List[dict] = []

    for spreadsheet_col in raw.columns[1:]:
        folder = raw.iat[0, spreadsheet_col]
        csv_name = raw.iat[1, spreadsheet_col]
        if pd.isna(folder) or pd.isna(csv_name):
            continue

        folder_clean = _clean_folder(folder)
        csv_clean = _clean_csv_name(csv_name)
        requested_columns: List[str] = []
        rules_or_notes: List[str] = []

        for row_idx in range(2, len(raw)):
            cell = raw.iat[row_idx, spreadsheet_col]
            if pd.isna(cell):
                continue
            item = repair_mojibake(str(cell))
            if not item:
                continue
            manifest_column = _manifest_column_name(item)
            if manifest_column is not None:
                requested_columns.append(manifest_column)
                kind = "column"
                item_out = manifest_column
            elif _is_rule_or_note(item):
                rules_or_notes.append(item)
                kind = "rule_or_note"
                item_out = item
            else:
                requested_columns.append(item)
                kind = "column"
                item_out = item
            item_rows.append(
                {
                    "target_key": csv_clean,
                    "folder": folder_clean,
                    "csv_name": csv_clean,
                    "relative_path": f"{folder_clean}/{csv_clean}.csv",
                    "spreadsheet_column_index": int(spreadsheet_col),
                    "spreadsheet_row_index": int(row_idx),
                    "kind": kind,
                    "item": item_out,
                    "manifest_item_raw": item,
                }
            )

        target_rows.append(
            {
                "target_key": csv_clean,
                "folder": folder_clean,
                "csv_name": csv_clean,
                "relative_path": f"{folder_clean}/{csv_clean}.csv",
                "spreadsheet_column_index": int(spreadsheet_col),
                "requested_columns": requested_columns,
                "rules_or_notes": rules_or_notes,
                "n_requested_columns": len(requested_columns),
                "n_rules_or_notes": len(rules_or_notes),
            }
        )

    return pd.DataFrame(target_rows), pd.DataFrame(item_rows)


def load_participants(
    participants_csv: str | Path,
    completed_only: bool = True,
) -> pd.DataFrame:
    """Load participant metadata and standardise the merge identifier."""
    participants = pd.read_csv(participants_csv)
    if completed_only and "Completed" in participants.columns:
        participants = participants[
            participants["Completed"].astype(str).str.upper().eq("Y")
        ].copy()
    if "participant_code" not in participants.columns:
        raise KeyError("QIF_participants.csv must contain 'participant_code'.")
    participants["name_code"] = participants["participant_code"].astype(str).str.strip()
    return participants.reset_index(drop=True)


def _participant_metadata(row: pd.Series) -> dict:
    metadata = {"name_code": row["name_code"]}
    for column in ["sex", "age", "height", "weight", "background type"]:
        if column in row.index:
            metadata[column] = row[column]
    return metadata


def _csv_path(data_root: Path, visit: str, name_code: str, relative_path: str) -> Path:
    return data_root / visit / "results" / name_code / Path(relative_path)


CSV_NAME_ALIASES = {
    # Historical Study 1 exports omit "stim" from the MVIC filename.
    "QIF_MVIC_EMG_RMS_stim_results_full.csv": (
        "QIF_MVIC_EMG_RMS_results_full.csv",
    ),
}


def _resolve_csv_path(
    data_root: Path,
    visit: str,
    name_code: str,
    relative_path: str,
) -> Path:
    """Resolve canonical or historical participant-prefixed CSV exports.

    Most manifest targets use an unprefixed filename. Some older EMG exports
    were saved as ``<participant>_<visit>_<filename>`` instead. The canonical
    path always takes precedence; aliases are only attempted when it is absent.
    """
    canonical = _csv_path(data_root, visit, name_code, relative_path)
    relative = Path(relative_path)
    filenames = [relative.name, *CSV_NAME_ALIASES.get(relative.name, ())]
    central_dir = canonical.parent
    participant_dir = (
        data_root
        / visit
        / f"{visit}_{name_code}"
        / "results"
        / relative.parent
    )

    candidates = [canonical]
    for directory in [central_dir, participant_dir]:
        for filename in filenames:
            candidates.extend(
                [
                    directory / filename,
                    directory / f"{name_code}_{visit}_{filename}",
                ]
            )

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.exists():
            return candidate
    return canonical


def _safe_read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [repair_mojibake(str(column).strip()) for column in out.columns]
    return out


def _select_columns(
    df: pd.DataFrame,
    requested_columns: Sequence[str],
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    requested = [repair_mojibake(column) for column in requested_columns]
    keep = [column for column in COMMON_ROW_KEYS if column in df.columns]
    keep.extend(column for column in requested if column in df.columns and column not in keep)
    missing = [column for column in requested if column not in df.columns]
    return df.loc[:, keep].copy(), keep, missing


def _add_identifiers(
    df: pd.DataFrame,
    *,
    visit: str,
    participant: pd.Series,
    csv_name: str,
    source_file: Path,
) -> pd.DataFrame:
    out = df.copy()
    out.insert(0, "source_row", range(len(out)))
    out.insert(0, "source_file", str(source_file))
    out.insert(0, "source_csv", csv_name)
    metadata = _participant_metadata(participant)
    for column in reversed(["name_code", "sex", "age", "height", "weight", "background type"]):
        if column in metadata:
            out.insert(0, column, metadata[column])
    out.insert(0, "visit", visit)
    return out


def _special_subset(df: pd.DataFrame, csv_name: str) -> Optional[pd.DataFrame]:
    """Return a special summary subset when a target has a known summary row."""
    if csv_name == "FT_UT_results_with_mean" and "Replicate" in df.columns:
        return df[df["Replicate"].astype(str).str.upper().eq("MEAN")].copy()
    if csv_name == "QIF_total_torque_results_norm" and "Set" in df.columns:
        return df[df["Set"].astype(str).str.upper().eq("TOTAL")].copy()
    return None


def _build_visit_target(
    *,
    manifest_row: pd.Series,
    visit: str,
    participants: pd.DataFrame,
    data_root: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[dict]]:
    frames: List[pd.DataFrame] = []
    special_frames: List[pd.DataFrame] = []
    audit_rows: List[dict] = []

    csv_name = manifest_row["csv_name"]
    relative_path = manifest_row["relative_path"]
    requested_columns = list(manifest_row["requested_columns"])
    for column in SUPPLEMENTAL_IMPORT_COLUMNS.get(csv_name, []):
        if column not in requested_columns:
            requested_columns.append(column)

    for _, participant in participants.iterrows():
        name_code = participant["name_code"]
        path = _resolve_csv_path(data_root, visit, name_code, relative_path)
        audit = {
            "visit": visit,
            "name_code": name_code,
            "csv_name": csv_name,
            "relative_path": relative_path,
            "source_file": str(path),
            "exists": path.exists(),
            "read_ok": False,
            "n_rows": 0,
            "n_columns_raw": 0,
            "kept_columns": "",
            "missing_requested_columns": "",
            "error": "",
        }
        if not path.exists():
            audit_rows.append(audit)
            continue

        try:
            raw = _normalise_columns(_safe_read_csv(path))
            selected, kept_columns, missing_columns = _select_columns(raw, requested_columns)
            selected = _add_identifiers(
                selected,
                visit=visit,
                participant=participant,
                csv_name=csv_name,
                source_file=path,
            )
            frames.append(selected)

            special = _special_subset(selected, csv_name)
            if special is not None:
                special_frames.append(special)

            audit.update(
                {
                    "read_ok": True,
                    "n_rows": len(raw),
                    "n_columns_raw": raw.shape[1],
                    "kept_columns": json.dumps(kept_columns, ensure_ascii=False),
                    "missing_requested_columns": json.dumps(missing_columns, ensure_ascii=False),
                }
            )
        except Exception as exc:  # pragma: no cover - audit is the recovery path
            audit["error"] = repr(exc)
        audit_rows.append(audit)

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    special_combined = (
        pd.concat(special_frames, ignore_index=True) if special_frames else pd.DataFrame()
    )
    return combined, special_combined, audit_rows


def recalculate_va_with_brownstein_correction(
    dfs: Dict[str, pd.DataFrame],
    *,
    strict: bool = True,
) -> pd.DataFrame:
    """Recalculate %VA using the Brownstein torque-at-stimulation correction.

    The participant-level source previously divided the superimposed twitch by
    ``T_atstim / MVC``. The intended correction multiplies the superimposed
    twitch by that fraction before normalising it to Db100. This function
    performs a visit- and MVIC-set-matched recalculation from the imported
    MVIC and Db100 tables, preserves the legacy estimate, and replaces
    ``%VA_corrected`` with the corrected value used downstream.
    """
    join_keys = ["visit", "name_code", "MVIC Set"]
    audit_rows: List[dict] = []

    for prefix in (*VISITS, "MERGED"):
        va_key = f"{prefix}_QIF_%VA_results"
        mvic_key = f"{prefix}_QIF_MVIC_results_full"
        db100_key = f"{prefix}_QIF_db_10_db_100_results"

        if va_key not in dfs or dfs[va_key].empty:
            continue

        missing_tables = [
            key for key in (mvic_key, db100_key)
            if key not in dfs or dfs[key].empty
        ]
        if missing_tables:
            message = (
                f"Cannot recalculate {va_key}; missing imported tables: "
                f"{missing_tables}"
            )
            if strict:
                raise KeyError(message)
            audit_rows.append({
                "scope": prefix,
                "n_va_rows": len(dfs[va_key]),
                "n_recalculated": 0,
                "n_invalid": len(dfs[va_key]),
                "status": message,
            })
            continue

        va = dfs[va_key].copy()
        mvic = dfs[mvic_key].copy()
        db100 = dfs[db100_key].copy()

        required = {
            va_key: [*join_keys, "%VA_corrected"],
            mvic_key: [
                *join_keys,
                "Superimposed Twitch (Nm)",
                "Onset Torque (Nm)",
                "Delta Peak Torque (Nm)",
            ],
            db100_key: [*join_keys, "Db_100 Torque (Nm)"],
        }
        for table_key, columns in required.items():
            missing = sorted(set(columns).difference(dfs[table_key].columns))
            if missing:
                raise KeyError(f"{table_key} is missing VA columns: {missing}")

        for table_key, frame in ((va_key, va), (mvic_key, mvic), (db100_key, db100)):
            duplicated = frame.duplicated(join_keys, keep=False)
            if duplicated.any():
                examples = frame.loc[duplicated, join_keys].head().to_dict("records")
                raise ValueError(
                    f"{table_key} has duplicate participant/visit/set keys: {examples}"
                )

        mvic_values = mvic[
            [
                *join_keys,
                "Superimposed Twitch (Nm)",
                "Onset Torque (Nm)",
                "Delta Peak Torque (Nm)",
            ]
        ]
        db100_values = db100[[*join_keys, "Db_100 Torque (Nm)"]]

        recalculated = va.merge(
            mvic_values,
            on=join_keys,
            how="left",
            validate="one_to_one",
        ).merge(
            db100_values,
            on=join_keys,
            how="left",
            validate="one_to_one",
        )

        numeric_columns = [
            "%VA_corrected",
            "Superimposed Twitch (Nm)",
            "Onset Torque (Nm)",
            "Delta Peak Torque (Nm)",
            "Db_100 Torque (Nm)",
        ]
        for column in numeric_columns:
            recalculated[column] = pd.to_numeric(
                recalculated[column], errors="coerce"
            )

        recalculated["%VA_corrected_legacy_inverse"] = recalculated[
            "%VA_corrected"
        ]
        recalculated["VA Torque Fraction"] = (
            recalculated["Onset Torque (Nm)"]
            / recalculated["Delta Peak Torque (Nm)"]
        )
        recalculated["Superimposed Twitch Corrected (Nm)"] = (
            recalculated["Superimposed Twitch (Nm)"]
            * recalculated["VA Torque Fraction"]
        )

        valid = (
            recalculated[numeric_columns].notna().all(axis=1)
            & recalculated["Delta Peak Torque (Nm)"].gt(0)
            & recalculated["Db_100 Torque (Nm)"].gt(0)
            & recalculated["Onset Torque (Nm)"].ge(0)
        )
        recalculated["%VA_corrected_Brownstein"] = pd.NA
        recalculated.loc[valid, "%VA_corrected_Brownstein"] = (
            1
            - recalculated.loc[valid, "Superimposed Twitch Corrected (Nm)"]
            / recalculated.loc[valid, "Db_100 Torque (Nm)"]
        ) * 100
        recalculated["%VA_corrected_Brownstein"] = pd.to_numeric(
            recalculated["%VA_corrected_Brownstein"], errors="coerce"
        )
        recalculated["VA recalculation status"] = "recalculated"
        recalculated.loc[~valid, "VA recalculation status"] = "invalid inputs"

        n_invalid = int((~valid).sum())
        if strict and n_invalid:
            bad_keys = recalculated.loc[~valid, join_keys].head().to_dict("records")
            raise ValueError(
                f"{va_key} has {n_invalid} rows that cannot be recalculated; "
                f"examples: {bad_keys}"
            )

        recalculated["%VA_corrected"] = recalculated[
            "%VA_corrected_Brownstein"
        ]
        dfs[va_key] = recalculated
        audit_rows.append({
            "scope": prefix,
            "n_va_rows": len(recalculated),
            "n_recalculated": int(valid.sum()),
            "n_invalid": n_invalid,
            "mean_legacy_va": recalculated[
                "%VA_corrected_legacy_inverse"
            ].mean(),
            "mean_brownstein_va": recalculated[
                "%VA_corrected_Brownstein"
            ].mean(),
            "mean_change_pp": (
                recalculated["%VA_corrected_Brownstein"]
                - recalculated["%VA_corrected_legacy_inverse"]
            ).mean(),
            "status": "ok" if n_invalid == 0 else "invalid inputs retained",
        })

    audit = pd.DataFrame(audit_rows)
    dfs["VA_RECALCULATION_AUDIT"] = audit
    return audit


def build_all_imports(
    paths: Study1Paths,
    manifest: pd.DataFrame,
    participants: Optional[pd.DataFrame] = None,
    visits: Sequence[str] = VISITS,
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Build V1_*, V2_*, and MERGED_* dataframes for every manifest target."""
    if participants is None:
        participants = load_participants(paths.participants_csv)

    dfs: Dict[str, pd.DataFrame] = {}
    audit_rows: List[dict] = []

    for _, manifest_row in manifest.iterrows():
        csv_name = manifest_row["csv_name"]
        visit_frames: Dict[str, pd.DataFrame] = {}
        special_visit_frames: Dict[str, pd.DataFrame] = {}

        for visit in visits:
            visit_df, special_df, target_audit = _build_visit_target(
                manifest_row=manifest_row,
                visit=visit,
                participants=participants,
                data_root=paths.data_root,
            )
            dfs[f"{visit}_{csv_name}"] = visit_df
            visit_frames[visit] = visit_df
            if not special_df.empty:
                dfs[f"{visit}_{csv_name}_SUMMARY"] = special_df
                special_visit_frames[visit] = special_df
            audit_rows.extend(target_audit)

        merged_frames = [frame for frame in visit_frames.values() if not frame.empty]
        dfs[f"MERGED_{csv_name}"] = (
            pd.concat(merged_frames, ignore_index=True) if merged_frames else pd.DataFrame()
        )

        if special_visit_frames:
            special_merged = [
                frame for frame in special_visit_frames.values() if not frame.empty
            ]
            dfs[f"MERGED_{csv_name}_SUMMARY"] = pd.concat(
                special_merged,
                ignore_index=True,
            )

    recalculate_va_with_brownstein_correction(dfs, strict=True)

    return dfs, pd.DataFrame(audit_rows)


def save_import_outputs(
    dfs: Mapping[str, pd.DataFrame],
    audit: pd.DataFrame,
    output_dir: str | Path,
    *,
    save_empty: bool = False,
) -> None:
    """Write explicit import outputs to CSV files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(out_dir / "import_audit.csv", index=False)
    for name, df in dfs.items():
        if df.empty and not save_empty:
            continue
        df.to_csv(out_dir / f"{name}.csv", index=False)


def publish_to_globals(dfs: Mapping[str, pd.DataFrame], namespace: dict) -> None:
    """Convenience helper for notebooks: publish V1_*, V2_*, MERGED_* names."""
    namespace.update(dfs)


def audit_summary(audit: pd.DataFrame) -> pd.DataFrame:
    """Summarise import completeness by target CSV."""
    if audit.empty:
        return audit.copy()
    grouped = audit.groupby("csv_name", dropna=False)
    return grouped.agg(
        expected=("csv_name", "size"),
        exists=("exists", "sum"),
        read_ok=("read_ok", "sum"),
        files_with_missing_requested_columns=(
            "missing_requested_columns",
            lambda values: sum(value not in ("", "[]") for value in values),
        ),
        files_with_errors=("error", lambda values: sum(bool(value) for value in values)),
        rows_loaded=("n_rows", "sum"),
    ).reset_index()
