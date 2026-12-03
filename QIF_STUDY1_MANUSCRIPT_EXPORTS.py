"""Manuscript export helpers for Study 1 QIF reliability outputs."""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd


RELIABILITY_COLUMNS = {
    "feature_key",
    "feature",
    "n",
    "icc_mixed_absolute_single",
    "cv_pct",
    "sem",
    "mdc95",
    "mdc95_pct",
}

DEFAULT_EXCLUDE_FILE_TOKENS = (
    "wide",
    "outlier_audit",
    "flagged_outliers",
    "removed_summary",
    "cleaned_long",
)


def safe_filename(text: str, *, max_length: int = 92) -> str:
    safe = re.sub(r'[\\/*?:"<>|()\[\]{}% ]+', "_", str(text)).strip("_")
    if len(safe) <= max_length:
        return safe
    digest = hashlib.sha1(safe.encode("utf-8")).hexdigest()[:8]
    return f"{safe[: max_length - 9].rstrip('_')}_{digest}"


def _safe_plot_path(parent: str | Path, prefix: str, feature_key: str) -> Path:
    parent = Path(parent)
    suffix = ".png"
    max_path_length = 240
    fixed_length = len(str(parent)) + 1 + len(prefix) + 1 + len(suffix)
    available = max_path_length - fixed_length
    filename_length = max(28, min(92, available))
    filename = f"{prefix}_{safe_filename(feature_key, max_length=filename_length)}{suffix}"
    return parent / filename


def _safe_copy_destination(
    parent: str | Path,
    *,
    tier: object,
    domain: object,
    component: object,
    kind: object,
    source_name: str,
    extension: str,
) -> Path:
    """Build a short, unique destination path for copied manuscript artifacts."""
    parent = Path(parent)
    tier_name = safe_filename(tier or "unknown", max_length=28)
    domain_name = safe_filename(domain or "unknown", max_length=36)
    dest_dir = parent / tier_name / domain_name

    source_stem = Path(source_name).stem
    digest = hashlib.sha1(
        f"{component}|{kind}|{source_stem}".encode("utf-8")
    ).hexdigest()[:8]
    stem = "_".join(
        part
        for part in [
            safe_filename(component or "component", max_length=35),
            safe_filename(kind or "artifact", max_length=22),
            safe_filename(source_stem, max_length=42),
            digest,
        ]
        if part
    )

    max_path_length = 240
    fixed_length = len(str(dest_dir)) + 1 + len(extension)
    available = max_path_length - fixed_length
    stem = safe_filename(stem, max_length=max(28, min(110, available)))
    return dest_dir / f"{stem}{extension}"


def _domain_from_path(path: Path, stats_path: Path) -> str:
    try:
        rel = path.relative_to(stats_path)
    except ValueError:
        return path.parent.name
    return rel.parts[0] if rel.parts else path.parent.name


def discover_reliability_csvs(
    stats_path: str | Path,
    *,
    include_outlier_outputs: bool = False,
    exclude_file_tokens: Sequence[str] = DEFAULT_EXCLUDE_FILE_TOKENS,
) -> list[Path]:
    """Find reliability summary csv files in the Study 1 stats tree."""
    stats_path = Path(stats_path)
    paths: list[Path] = []
    for path in stats_path.rglob("*.csv"):
        name = path.name.lower()
        path_parts = {part.lower() for part in path.parts}
        if "manuscript_reliability_exports" in path_parts:
            continue
        if "reliability" not in name:
            continue
        if not include_outlier_outputs and "outlier_sensitivity" in path.parts:
            continue
        if any(token.lower() in name for token in exclude_file_tokens):
            continue
        paths.append(path)
    return sorted(paths)


def load_reliability_master(
    stats_path: str | Path,
    *,
    include_outlier_outputs: bool = False,
) -> pd.DataFrame:
    """Load all reliability summary tables and annotate their source location."""
    stats_path = Path(stats_path)
    frames: list[pd.DataFrame] = []
    for path in discover_reliability_csvs(
        stats_path,
        include_outlier_outputs=include_outlier_outputs,
    ):
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if not RELIABILITY_COLUMNS.issubset(df.columns):
            continue
        component_path = path.parent
        df = df.copy()
        df.insert(0, "domain", _domain_from_path(path, stats_path))
        df.insert(1, "component", component_path.name)
        df.insert(2, "reliability_csv", str(path))
        df.insert(3, "component_path", str(component_path))
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def classify_reliability_candidates(
    reliability_df: pd.DataFrame,
    *,
    primary_min_icc: float = 0.75,
    primary_max_cv_pct: float = 20.0,
    primary_max_mdc95_pct: Optional[float] = None,
    secondary_min_icc: float = 0.50,
    secondary_max_cv_pct: float = 30.0,
    secondary_max_mdc95_pct: Optional[float] = None,
) -> pd.DataFrame:
    """Assign manuscript candidate tiers and explicit modelling pools."""
    df = reliability_df.copy()
    icc = pd.to_numeric(df.get("icc_mixed_absolute_single"), errors="coerce")
    cv = pd.to_numeric(df.get("cv_pct"), errors="coerce")
    mdc_pct = pd.to_numeric(df.get("mdc95_pct"), errors="coerce")

    primary = (icc >= primary_min_icc) & (cv <= primary_max_cv_pct)
    secondary = icc >= secondary_min_icc
    if primary_max_mdc95_pct is not None:
        primary &= mdc_pct <= primary_max_mdc95_pct
    if secondary_max_mdc95_pct is not None:
        secondary &= mdc_pct <= secondary_max_mdc95_pct

    df["candidate_tier"] = "exploratory"
    df.loc[secondary, "candidate_tier"] = "secondary"
    df.loc[primary, "candidate_tier"] = "primary"

    secondary_high_icc_high_cv = (
        df["candidate_tier"].eq("secondary")
        & (icc >= primary_min_icc)
        & (cv > primary_max_cv_pct)
        & (cv <= secondary_max_cv_pct)
    )
    secondary_moderate_icc_low_cv = (
        df["candidate_tier"].eq("secondary")
        & (icc >= secondary_min_icc)
        & (icc < primary_min_icc)
        & (cv <= primary_max_cv_pct)
    )
    secondary_moderate_icc_high_cv = (
        df["candidate_tier"].eq("secondary")
        & (icc >= secondary_min_icc)
        & (icc < primary_min_icc)
        & (cv > primary_max_cv_pct)
        & (cv <= secondary_max_cv_pct)
    )
    secondary_other = (
        df["candidate_tier"].eq("secondary")
        & (
            cv.isna()
            | (cv > secondary_max_cv_pct)
            | (
                (icc >= primary_min_icc)
                & (cv <= primary_max_cv_pct)
            )
        )
    )

    df["candidate_pool"] = "exploratory"
    df.loc[df["candidate_tier"].eq("primary"), "candidate_pool"] = "primary"
    df.loc[secondary_high_icc_high_cv, "candidate_pool"] = "secondary_high_icc_high_cv"
    df.loc[secondary_moderate_icc_low_cv, "candidate_pool"] = "secondary_moderate_icc_low_cv"
    df.loc[secondary_moderate_icc_high_cv, "candidate_pool"] = "secondary_moderate_icc_high_cv"
    df.loc[secondary_other, "candidate_pool"] = "secondary_other"
    df.loc[
        df["candidate_tier"].eq("secondary")
        & df["candidate_pool"].eq("exploratory"),
        "candidate_pool",
    ] = "secondary_other"

    df["recommended_role"] = df["candidate_tier"].map(
        {
            "primary": "Manuscript primary reliability candidate",
            "secondary": "Manuscript secondary/supporting candidate",
            "exploratory": "Exploratory or unstable reliability candidate",
        }
    )
    return df


def candidate_tier_tables(classified_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return one dataframe per reliability tier."""
    return {
        tier: classified_df[classified_df["candidate_tier"].eq(tier)].copy()
        for tier in ["primary", "secondary", "exploratory"]
    }


def candidate_pool_tables(classified_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return one dataframe per explicit reliability candidate pool."""
    if "candidate_pool" not in classified_df.columns:
        return {}
    return {
        pool: classified_df[classified_df["candidate_pool"].eq(pool)].copy()
        for pool in [
            "primary",
            "secondary_high_icc_high_cv",
            "secondary_moderate_icc_low_cv",
            "secondary_moderate_icc_high_cv",
            "secondary_other",
            "exploratory",
        ]
    }


def _candidate_export_columns(df: pd.DataFrame) -> list[str]:
    preferred = [
        "candidate_pool",
        "candidate_tier",
        "domain",
        "component",
        "source_table",
        "feature",
        "metric",
        "metric_label",
        "icc_mixed_absolute_single",
        "cv_pct",
        "sem",
        "mdc95",
        "mdc95_pct",
        "n",
        "n_pairs",
        "feature_key",
        "reliability_csv",
        "component_path",
    ]
    cols = [col for col in preferred if col in df.columns]
    cols.extend([col for col in df.columns if col not in cols])
    return cols


def prepare_hypothesis_annotation_table(
    reliability_df: pd.DataFrame,
    *,
    include_exploratory: bool = False,
) -> pd.DataFrame:
    """Prepare a ranked reliability-candidate table with blank hypothesis notes."""
    df = reliability_df.copy()
    if "candidate_pool" not in df.columns:
        raise KeyError("reliability_df must contain 'candidate_pool'. Re-run classify_reliability_candidates().")
    if not include_exploratory:
        df = df[~df["candidate_pool"].eq("exploratory")].copy()

    pool_rank = {
        "primary": 0,
        "secondary_moderate_icc_low_cv": 1,
        "secondary_high_icc_high_cv": 2,
        "secondary_moderate_icc_high_cv": 3,
        "secondary_other": 4,
        "exploratory": 5,
    }
    df["candidate_pool_rank"] = df["candidate_pool"].map(pool_rank).fillna(99)
    df["icc_mixed_absolute_single"] = pd.to_numeric(df["icc_mixed_absolute_single"], errors="coerce")
    df["cv_pct"] = pd.to_numeric(df["cv_pct"], errors="coerce")
    df = df.sort_values(
        ["candidate_pool_rank", "domain", "source_table", "icc_mixed_absolute_single", "cv_pct"],
        ascending=[True, True, True, False, True],
    )

    annotation_cols = {
        "hypothesis_component": "",
        "include_for_modelling": "",
        "model_priority": "",
        "analysis_notes": "",
    }
    insert_at = 0
    for col, default in annotation_cols.items():
        if col not in df.columns:
            df.insert(insert_at, col, default)
            insert_at += 1

    return df[_candidate_export_columns(df)].reset_index(drop=True)


def save_hypothesis_annotation_workbook(
    reliability_df: pd.DataFrame,
    output_path: str | Path,
    *,
    include_exploratory: bool = False,
) -> Path:
    """Save candidate pools to an Excel workbook for manual hypothesis annotation."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    annotated = prepare_hypothesis_annotation_table(
        reliability_df,
        include_exploratory=include_exploratory,
    )
    pools = candidate_pool_tables(annotated)
    if not include_exploratory:
        pools = {key: value for key, value in pools.items() if key != "exploratory"}

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        annotated.to_excel(writer, sheet_name="all_candidate_pools", index=False)
        for pool, table in pools.items():
            sheet_name = safe_filename(pool, max_length=31)
            table.to_excel(writer, sheet_name=sheet_name, index=False)

    print(f"Saved hypothesis annotation workbook: {output_path}")
    return output_path


def _feature_plot_matches(component_path: Path, feature_key: str) -> list[Path]:
    matches: list[Path] = []
    for plot_dir in component_path.rglob("*"):
        if not plot_dir.is_dir():
            continue
        for prefix in ["paired_v1_v2", "bland_altman"]:
            expected = _safe_plot_path(plot_dir, prefix, feature_key)
            if expected.exists():
                matches.append(expected)
    return sorted(set(matches))


def build_candidate_figure_manifest(classified_df: pd.DataFrame) -> pd.DataFrame:
    """Map classified features to any paired/Bland-Altman figures already saved."""
    rows: list[dict] = []
    if classified_df.empty or "component_path" not in classified_df.columns:
        return pd.DataFrame()
    for _, row in classified_df.iterrows():
        feature_key = str(row.get("feature_key", ""))
        component_path = Path(str(row.get("component_path", "")))
        if not feature_key or not component_path.exists():
            continue
        for plot_path in _feature_plot_matches(component_path, feature_key):
            plot_kind = "paired_v1_v2" if plot_path.name.startswith("paired_v1_v2") else "bland_altman"
            rows.append(
                {
                    "candidate_tier": row.get("candidate_tier"),
                    "domain": row.get("domain"),
                    "component": row.get("component"),
                    "source_table": row.get("source_table"),
                    "feature_key": feature_key,
                    "feature": row.get("feature"),
                    "plot_kind": plot_kind,
                    "plot_path": str(plot_path),
                }
            )
    return pd.DataFrame(rows)


def save_manuscript_reliability_exports(
    reliability_df: pd.DataFrame,
    output_dir: str | Path,
    *,
    copy_figures: bool = True,
    include_outlier_reports: bool = True,
) -> dict[str, Path]:
    """Save master reliability tables and copy candidate figures into tier folders."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    master_path = output_dir / "study1_reliability_master_summary.csv"
    reliability_df.to_csv(master_path, index=False)
    paths["master_summary"] = master_path
    print(f"Saved reliability master summary: {master_path}")

    for tier, table in candidate_tier_tables(reliability_df).items():
        tier_dir = output_dir / tier
        tier_dir.mkdir(parents=True, exist_ok=True)
        path = tier_dir / f"study1_reliability_{tier}_candidates.csv"
        table.to_csv(path, index=False)
        paths[f"{tier}_candidates"] = path
        print(f"Saved {tier} candidates: {path}")

    for pool, table in candidate_pool_tables(reliability_df).items():
        pool_dir = output_dir / "candidate_pools"
        pool_dir.mkdir(parents=True, exist_ok=True)
        path = pool_dir / f"study1_reliability_{pool}_candidates.csv"
        table.to_csv(path, index=False)
        paths[f"{pool}_candidates"] = path
        print(f"Saved {pool} candidates: {path}")

    figure_manifest = build_candidate_figure_manifest(reliability_df)
    manifest_path = output_dir / "study1_reliability_candidate_figure_manifest.csv"
    figure_manifest.to_csv(manifest_path, index=False)
    paths["figure_manifest"] = manifest_path
    print(f"Saved figure manifest: {manifest_path}")

    figure_copy_rows: list[dict] = []
    if copy_figures and not figure_manifest.empty:
        for _, row in figure_manifest.iterrows():
            src = Path(row["plot_path"])
            dest = _safe_copy_destination(
                output_dir / "candidate_figures",
                tier=row.get("candidate_tier"),
                domain=row.get("domain"),
                component=row.get("component"),
                kind=row.get("plot_kind"),
                source_name=src.name,
                extension=src.suffix or ".png",
            )
            status = "copied"
            error = ""
            if not src.exists():
                status = "missing_source"
            else:
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest)
                except OSError as exc:
                    status = "copy_failed"
                    error = str(exc)
            figure_copy_rows.append(
                {
                    **row.to_dict(),
                    "copy_status": status,
                    "copied_path": str(dest) if status == "copied" else "",
                    "copy_error": error,
                }
            )
        figure_copy_manifest = pd.DataFrame(figure_copy_rows)
        figure_copy_manifest_path = output_dir / "study1_reliability_candidate_figure_copy_manifest.csv"
        figure_copy_manifest.to_csv(figure_copy_manifest_path, index=False)
        paths["figure_copy_manifest"] = figure_copy_manifest_path
        copied_n = int(figure_copy_manifest["copy_status"].eq("copied").sum())
        failed_n = int((~figure_copy_manifest["copy_status"].eq("copied")).sum())
        print(f"Copied candidate figures under: {output_dir / 'candidate_figures'}")
        print(f"Figure copies: {copied_n} copied, {failed_n} skipped/failed")
        print(f"Saved figure copy manifest: {figure_copy_manifest_path}")

    if include_outlier_reports:
        outlier_manifest = collect_outlier_report_manifest(reliability_df)
        outlier_manifest_path = output_dir / "study1_outlier_report_manifest.csv"
        outlier_manifest.to_csv(outlier_manifest_path, index=False)
        paths["outlier_manifest"] = outlier_manifest_path
        print(f"Saved outlier report manifest: {outlier_manifest_path}")
        copy_outlier_reports(outlier_manifest, output_dir / "outlier_reports")
    return paths


def collect_outlier_report_manifest(classified_df: pd.DataFrame) -> pd.DataFrame:
    """Find outlier sensitivity csv files for components represented in candidate tiers."""
    rows: list[dict] = []
    if classified_df.empty or "component_path" not in classified_df.columns:
        return pd.DataFrame()
    component_tiers = (
        classified_df[["component_path", "candidate_tier", "domain", "component"]]
        .drop_duplicates()
        .copy()
    )
    for _, row in component_tiers.iterrows():
        outlier_dir = Path(str(row["component_path"])) / "outlier_sensitivity"
        if not outlier_dir.exists():
            continue
        for path in outlier_dir.glob("*.csv"):
            rows.append(
                {
                    "candidate_tier": row["candidate_tier"],
                    "domain": row["domain"],
                    "component": row["component"],
                    "report_type": path.stem,
                    "report_path": str(path),
                }
            )
    return pd.DataFrame(rows)


def copy_outlier_reports(outlier_manifest: pd.DataFrame, output_dir: str | Path) -> None:
    """Copy outlier reports into primary/secondary/exploratory subfolders."""
    if outlier_manifest.empty:
        return
    output_dir = Path(output_dir)
    copy_rows: list[dict] = []
    for _, row in outlier_manifest.iterrows():
        src = Path(row["report_path"])
        dest = _safe_copy_destination(
            output_dir,
            tier=row.get("candidate_tier"),
            domain=row.get("domain"),
            component=row.get("component"),
            kind=row.get("report_type"),
            source_name=src.name,
            extension=src.suffix or ".csv",
        )
        status = "copied"
        error = ""
        if not src.exists():
            status = "missing_source"
        else:
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
            except OSError as exc:
                status = "copy_failed"
                error = str(exc)
        copy_rows.append(
            {
                **row.to_dict(),
                "copy_status": status,
                "copied_path": str(dest) if status == "copied" else "",
                "copy_error": error,
            }
        )
    copy_manifest = pd.DataFrame(copy_rows)
    copy_manifest_path = output_dir / "study1_outlier_report_copy_manifest.csv"
    copy_manifest.to_csv(copy_manifest_path, index=False)
    copied_n = int(copy_manifest["copy_status"].eq("copied").sum()) if not copy_manifest.empty else 0
    failed_n = int((~copy_manifest["copy_status"].eq("copied")).sum()) if not copy_manifest.empty else 0
    print(f"Copied outlier reports under: {output_dir}")
    print(f"Outlier report copies: {copied_n} copied, {failed_n} skipped/failed")
    print(f"Saved outlier report copy manifest: {copy_manifest_path}")
