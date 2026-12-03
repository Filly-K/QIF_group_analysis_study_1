"""NIRS-derived outcomes for Study 1 QIF reliability analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

import pandas as pd


ID_COLS = [
    "visit",
    "name_code",
    "sex",
    "age",
    "height",
    "weight",
    "background type",
]

SOURCE_CONFIG = {
    "MERGED_raw_SmO2_slopes_results": {
        "source_table": "QIF_NIRS_raw_SmO2_slopes",
        "source_label": "QIF Sets NIRS SmO2 Raw",
        "signal": "SmO2",
        "processing": "raw",
    },
    "MERGED_hampel_SmO2_slopes_results": {
        "source_table": "QIF_NIRS_hampel_SmO2_slopes",
        "source_label": "QIF Sets NIRS SmO2 Hampel",
        "signal": "SmO2",
        "processing": "hampel",
    },
    "MERGED_uniform_SmO2_slopes_results": {
        "source_table": "QIF_NIRS_uniform_SmO2_slopes",
        "source_label": "QIF Sets NIRS SmO2 Uniform",
        "signal": "SmO2",
        "processing": "uniform",
    },
    "MERGED_raw_THb_slopes_results": {
        "source_table": "QIF_NIRS_raw_THb_slopes",
        "source_label": "QIF Sets NIRS THb Raw",
        "signal": "THb",
        "processing": "raw",
    },
    "MERGED_hampel_THb_slopes_results": {
        "source_table": "QIF_NIRS_hampel_THb_slopes",
        "source_label": "QIF Sets NIRS THb Hampel",
        "signal": "THb",
        "processing": "hampel",
    },
    "MERGED_uniform_THb_slopes_results": {
        "source_table": "QIF_NIRS_uniform_THb_slopes",
        "source_label": "QIF Sets NIRS THb Uniform",
        "signal": "THb",
        "processing": "uniform",
    },
}

KINETICS_SOURCE_CONFIG = {
    "MERGED_NIRS_kinetics_raw_params": {
        "source_table": "QIF_NIRS_kinetics_raw",
        "source_label": "QIF MVIC NIRS Kinetics Raw",
        "processing": "raw",
    },
    "MERGED_NIRS_kinetics_hampel_params": {
        "source_table": "QIF_NIRS_kinetics_hampel",
        "source_label": "QIF MVIC NIRS Kinetics Hampel",
        "processing": "hampel",
    },
    "MERGED_NIRS_kinetics_smoothed_params": {
        "source_table": "QIF_NIRS_kinetics_smoothed",
        "source_label": "QIF MVIC NIRS Kinetics Smoothed",
        "processing": "smoothed",
    },
}

COMPONENT_CONFIG = {
    "QIF_NIRS_SMO2_RAW": ["MERGED_raw_SmO2_slopes_results"],
    "QIF_NIRS_SMO2_HAMPEL": ["MERGED_hampel_SmO2_slopes_results"],
    "QIF_NIRS_SMO2_UNIFORM": ["MERGED_uniform_SmO2_slopes_results"],
    "QIF_NIRS_THB_RAW": ["MERGED_raw_THb_slopes_results"],
    "QIF_NIRS_THB_HAMPEL": ["MERGED_hampel_THb_slopes_results"],
    "QIF_NIRS_THB_UNIFORM": ["MERGED_uniform_THb_slopes_results"],
    "QIF_NIRS_SMO2_ALL": [
        "MERGED_raw_SmO2_slopes_results",
        "MERGED_hampel_SmO2_slopes_results",
        "MERGED_uniform_SmO2_slopes_results",
    ],
    "QIF_NIRS_THB_ALL": [
        "MERGED_raw_THb_slopes_results",
        "MERGED_hampel_THb_slopes_results",
        "MERGED_uniform_THb_slopes_results",
    ],
    "QIF_NIRS_ALL": list(SOURCE_CONFIG),
    "QIF_NIRS_KINETICS_RAW": ["MERGED_NIRS_kinetics_raw_params"],
    "QIF_NIRS_KINETICS_HAMPEL": ["MERGED_NIRS_kinetics_hampel_params"],
    "QIF_NIRS_KINETICS_SMOOTHED": ["MERGED_NIRS_kinetics_smoothed_params"],
    "QIF_NIRS_KINETICS_ALL": list(KINETICS_SOURCE_CONFIG),
}

PROCESSING_METRICS = {
    "Original Duration",
    "Slope Duration",
    "Amount Removed",
    "original_duration_s",
    "slope_duration_s",
}

NON_FEATURE_COLS = {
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
    "Set",
    "set_idx",
    "signal",
}

METRIC_DISPLAY_LABELS = {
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
}


def _available_id_cols(df: pd.DataFrame) -> list[str]:
    return [col for col in ID_COLS if col in df.columns]


def _base_metadata(row: pd.Series, id_cols: Sequence[str]) -> dict:
    return {col: row[col] for col in id_cols if col in row.index}


def _set_label(value) -> str:
    if pd.isna(value):
        return "NA"
    text = str(value).strip()
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text


def _normalise_qif_set_value(value: object) -> str:
    text = str(value).strip()
    if text.lower().startswith("set "):
        text = text[4:].strip()
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except ValueError:
        pass
    return text.lower()


def _normalise_qif_set_filter(qif_set: Optional[object]) -> Optional[set[str]]:
    if qif_set is None:
        return None
    if isinstance(qif_set, (str, int, float)):
        values = [qif_set]
    else:
        values = list(qif_set)
    return {_normalise_qif_set_value(value) for value in values}


def _make_feature_key(source_table: str, feature_label: str) -> str:
    clean = (
        str(feature_label)
        .replace(" ", "_")
        .replace("/", "_per_")
        .replace("%", "pct")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
        .replace("__", "_")
    )
    while "__" in clean:
        clean = clean.replace("__", "_")
    return f"{source_table}__{clean.strip('_')}"


def _metric_label(column: str) -> str:
    return METRIC_DISPLAY_LABELS.get(str(column), str(column).replace("_", " "))


def _data_columns(
    df: pd.DataFrame,
    *,
    include_processing_metrics: bool = False,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
) -> list[str]:
    columns = [col for col in df.columns if col not in NON_FEATURE_COLS]
    if not include_processing_metrics:
        columns = [col for col in columns if col not in PROCESSING_METRICS]

    numeric_columns = [
        col
        for col in columns
        if pd.to_numeric(df[col], errors="coerce").notna().any()
    ]
    if include_keywords:
        include = tuple(str(item).lower() for item in include_keywords)
        numeric_columns = [
            col for col in numeric_columns if any(key in str(col).lower() for key in include)
        ]
    if exclude_keywords:
        exclude = tuple(str(item).lower() for item in exclude_keywords)
        numeric_columns = [
            col for col in numeric_columns if not any(key in str(col).lower() for key in exclude)
        ]
    return numeric_columns


def _normalise_signal_filter(signals: Optional[object]) -> Optional[set[str]]:
    if signals is None:
        return None
    if isinstance(signals, str):
        values = [signals]
    else:
        values = list(signals)
    return {str(value).strip().lower() for value in values}


def wide_nirs_table_to_long(
    df: pd.DataFrame,
    *,
    source_table: str,
    source_label: str,
    signal: str,
    processing: str,
    include_set_in_feature: bool = True,
    qif_set: Optional[object] = None,
    include_processing_metrics: bool = False,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Convert one imported wide NIRS slopes dataframe into tidy reliability features."""
    if df.empty:
        return pd.DataFrame()

    id_cols = _available_id_cols(df)
    qif_set_filter = _normalise_qif_set_filter(qif_set)
    data_columns = _data_columns(
        df,
        include_processing_metrics=include_processing_metrics,
        include_keywords=include_keywords,
        exclude_keywords=exclude_keywords,
    )
    rows: list[dict] = []

    for _, row in df.iterrows():
        set_id = _set_label(row.get("Set")) if "Set" in row.index else None
        if qif_set_filter is not None and _normalise_qif_set_value(set_id) not in qif_set_filter:
            continue
        for column in data_columns:
            value = pd.to_numeric(row.get(column), errors="coerce")
            if pd.isna(value):
                continue
            metric_label = _metric_label(column)
            feature_label = f"{signal} {metric_label}"
            if include_set_in_feature and set_id is not None:
                feature_label = f"Set {set_id} {feature_label}"

            out = _base_metadata(row, id_cols)
            out.update(
                {
                    "source_table": source_table,
                    "source_label": source_label,
                    "source_column": column,
                    "signal": signal,
                    "processing": processing,
                    "variable": signal,
                    "metric": column,
                    "metric_label": metric_label,
                    "feature": feature_label,
                    "feature_key": _make_feature_key(source_table, feature_label),
                    "value": float(value),
                }
            )
            if set_id is not None:
                out["set_id"] = set_id
            rows.append(out)

    return pd.DataFrame(rows)


def nirs_kinetics_table_to_long(
    df: pd.DataFrame,
    *,
    source_table: str,
    source_label: str,
    processing: str,
    include_set_in_feature: bool = True,
    qif_set: Optional[object] = None,
    signals: Optional[object] = None,
    include_processing_metrics: bool = False,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Convert one imported long NIRS kinetics dataframe into tidy reliability features."""
    if df.empty:
        return pd.DataFrame()
    if "signal" not in df.columns:
        raise KeyError("NIRS kinetics tables require a 'signal' column.")

    id_cols = _available_id_cols(df)
    qif_set_filter = _normalise_qif_set_filter(qif_set)
    signal_filter = _normalise_signal_filter(signals)
    data_columns = _data_columns(
        df,
        include_processing_metrics=include_processing_metrics,
        include_keywords=include_keywords,
        exclude_keywords=exclude_keywords,
    )
    rows: list[dict] = []

    for _, row in df.iterrows():
        signal = str(row.get("signal", "")).strip()
        if signal_filter is not None and signal.lower() not in signal_filter:
            continue

        set_id = _set_label(row.get("set_idx")) if "set_idx" in row.index else None
        if qif_set_filter is not None and _normalise_qif_set_value(set_id) not in qif_set_filter:
            continue

        for column in data_columns:
            value = pd.to_numeric(row.get(column), errors="coerce")
            if pd.isna(value):
                continue
            metric_label = _metric_label(column)
            feature_label = f"{signal} {metric_label}".strip()
            if include_set_in_feature and set_id is not None:
                feature_label = f"Set {set_id} {feature_label}"

            out = _base_metadata(row, id_cols)
            out.update(
                {
                    "source_table": source_table,
                    "source_label": source_label,
                    "source_column": column,
                    "signal": signal,
                    "processing": processing,
                    "variable": signal,
                    "metric": column,
                    "metric_label": metric_label,
                    "feature": feature_label,
                    "feature_key": _make_feature_key(source_table, feature_label),
                    "value": float(value),
                }
            )
            if set_id is not None:
                out["set_id"] = set_id
            rows.append(out)

    return pd.DataFrame(rows)


def build_nirs_features(
    dfs: Mapping[str, pd.DataFrame],
    *,
    include_sources: Optional[Sequence[str]] = None,
    include_set_in_feature: bool = True,
    qif_set: Optional[object] = None,
    include_processing_metrics: bool = False,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Build tidy long NIRS reliability features from imported Study 1 dataframes."""
    config = SOURCE_CONFIG
    if include_sources is not None:
        include_set = {str(source) for source in include_sources}
        config = {
            key: value
            for key, value in config.items()
            if key in include_set or value.get("source_table") in include_set
        }

    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    for df_key, meta in config.items():
        if df_key not in dfs:
            missing.append(df_key)
            continue
        frames.append(
            wide_nirs_table_to_long(
                dfs[df_key],
                source_table=meta["source_table"],
                source_label=meta["source_label"],
                signal=meta["signal"],
                processing=meta["processing"],
                include_set_in_feature=include_set_in_feature,
                qif_set=qif_set,
                include_processing_metrics=include_processing_metrics,
                include_keywords=include_keywords,
                exclude_keywords=exclude_keywords,
            )
        )

    if missing:
        raise KeyError(f"Missing imported NIRS dataframe(s): {missing}")
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False).dropna(subset=["value"]).reset_index(drop=True)


def build_nirs_kinetics_features(
    dfs: Mapping[str, pd.DataFrame],
    *,
    include_sources: Optional[Sequence[str]] = None,
    include_set_in_feature: bool = True,
    qif_set: Optional[object] = None,
    signals: Optional[object] = None,
    include_processing_metrics: bool = False,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Build tidy long NIRS kinetics reliability features from imported Study 1 dataframes."""
    config = KINETICS_SOURCE_CONFIG
    if include_sources is not None:
        include_set = {str(source) for source in include_sources}
        config = {
            key: value
            for key, value in config.items()
            if key in include_set or value.get("source_table") in include_set
        }

    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    for df_key, meta in config.items():
        if df_key not in dfs:
            missing.append(df_key)
            continue
        frames.append(
            nirs_kinetics_table_to_long(
                dfs[df_key],
                source_table=meta["source_table"],
                source_label=meta["source_label"],
                processing=meta["processing"],
                include_set_in_feature=include_set_in_feature,
                qif_set=qif_set,
                signals=signals,
                include_processing_metrics=include_processing_metrics,
                include_keywords=include_keywords,
                exclude_keywords=exclude_keywords,
            )
        )

    if missing:
        raise KeyError(f"Missing imported NIRS kinetics dataframe(s): {missing}")
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False).dropna(subset=["value"]).reset_index(drop=True)


def build_nirs_component_features(
    dfs: Mapping[str, pd.DataFrame],
    component: str,
    *,
    include_set_in_feature: bool = True,
    qif_set: Optional[object] = None,
    signals: Optional[object] = None,
    include_processing_metrics: bool = False,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Build one explicit NIRS reliability component."""
    if component not in COMPONENT_CONFIG:
        raise KeyError(
            f"Unknown NIRS component: {component!r}. "
            f"Use one of: {list(COMPONENT_CONFIG)}"
        )
    include_sources = COMPONENT_CONFIG[component]
    if all(source in KINETICS_SOURCE_CONFIG for source in include_sources):
        return build_nirs_kinetics_features(
            dfs,
            include_sources=include_sources,
            include_set_in_feature=include_set_in_feature,
            qif_set=qif_set,
            signals=signals,
            include_processing_metrics=include_processing_metrics,
            include_keywords=include_keywords,
            exclude_keywords=exclude_keywords,
        )
    return build_nirs_features(
        dfs,
        include_sources=include_sources,
        include_set_in_feature=include_set_in_feature,
        qif_set=qif_set,
        include_processing_metrics=include_processing_metrics,
        include_keywords=include_keywords,
        exclude_keywords=exclude_keywords,
    )


def build_all_nirs_components(
    dfs: Mapping[str, pd.DataFrame],
    *,
    components: Optional[Sequence[str]] = None,
    include_set_in_feature: bool = True,
    qif_set: Optional[object] = None,
    signals: Optional[object] = None,
    include_processing_metrics: bool = False,
) -> dict[str, pd.DataFrame]:
    """Build all requested NIRS reliability components as separate tidy tables."""
    selected = list(components or COMPONENT_CONFIG.keys())
    return {
        component: build_nirs_component_features(
            dfs,
            component,
            include_set_in_feature=include_set_in_feature,
            qif_set=qif_set,
            signals=signals,
            include_processing_metrics=include_processing_metrics,
        )
        for component in selected
    }


def nirs_feature_inventory(nirs_long: pd.DataFrame) -> pd.DataFrame:
    """Summarise NIRS feature coverage by source, signal, processing, metric, set, and visit."""
    if nirs_long.empty:
        return nirs_long.copy()
    group_cols = [
        col
        for col in [
            "source_table",
            "source_label",
            "feature_key",
            "feature",
            "signal",
            "processing",
            "metric_label",
            "set_id",
            "visit",
        ]
        if col in nirs_long.columns
    ]
    return (
        nirs_long.groupby(group_cols, dropna=False)
        .agg(
            n_rows=("value", "size"),
            n_participants=("name_code", "nunique"),
            mean=("value", "mean"),
            sd=("value", "std"),
        )
        .reset_index()
    )


def save_nirs_outputs(
    nirs_long: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str = "nirs",
    reliability_df: Optional[pd.DataFrame] = None,
    reliability_wide_df: Optional[pd.DataFrame] = None,
) -> None:
    """Save NIRS features, inventory, and optional reliability outputs."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    long_path = out_dir / f"{prefix}_features_long.csv"
    inventory_path = out_dir / f"{prefix}_feature_inventory.csv"

    nirs_long.to_csv(long_path, index=False)
    nirs_feature_inventory(nirs_long).to_csv(inventory_path, index=False)

    print(f"Saved NIRS long features: {long_path}")
    print(f"Saved NIRS feature inventory: {inventory_path}")

    if reliability_df is not None:
        reliability_path = out_dir / f"{prefix}_reliability.csv"
        reliability_df.to_csv(reliability_path, index=False)
        print(f"Saved NIRS reliability: {reliability_path}")

    if reliability_wide_df is not None:
        reliability_wide_path = out_dir / f"{prefix}_reliability_wide.csv"
        reliability_wide_df.to_csv(reliability_wide_path, index=False)
        print(f"Saved NIRS reliability wide: {reliability_wide_path}")
