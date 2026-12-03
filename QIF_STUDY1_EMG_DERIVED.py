"""EMG-derived outcomes for Study 1 QIF reliability analyses."""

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
    "MERGED_QIF_EMG_RMS_extension_sets_results": {
        "source_table": "QIF_EMG_RMS_raw",
        "source_label": "QIF EMG RMS",
    },
    "MERGED_QIF_EMG_RMS_extension_sets_normalised_results": {
        "source_table": "QIF_EMG_RMS_normalised",
        "source_label": "QIF Normalised EMG RMS",
    },
    "MERGED_qif_emg_integral_auc_drift_summary": {
        "source_table": "QIF_EMG_AUC_drift",
        "source_label": "QIF EMG AUC Drift",
    },
    "MERGED_QIF_EMG_PSD_results": {
        "source_table": "QIF_EMG_PSD_set_values",
        "source_label": "QIF EMG Power Spectrum",
    },
    "MERGED_QIF_psd_drift_analysis": {
        "source_table": "QIF_EMG_PSD_drift",
        "source_label": "QIF EMG Power Spectrum Drift",
    },
}

RMS_LEVEL_TERMS = [
    "SD of Mean (between reps)",
    "CV of Mean (between reps)",
    "SD of Peak (between reps)",
    "CV of Peak (between reps)",
    "SD of Max0.2s (between reps)",
    "CV of Max0.2s (between reps)",
    "Average Peak",
    "Average Extension",
    "Max 0.2s",
    "Average Max 0.2s",
    "Total (norm to 100 reps)",
]

AUC_LEVEL_TERMS = [
    "SD of AUC (between reps)",
    "CV of AUC (between reps)",
    "Average Extension Integral (AUC)",
    "Total AUC (raw)",
    "Total AUC (norm to 100 reps)",
]

DRIFT_TOKENS = ["Δ", "Delta", "Slope"]

EMG_CHANNELS = ["Proximal", "Bipolar"]

COMPONENT_CONFIG = {
    "QIF_EMG_RMS_DRIFT": {
        "df_key": "MERGED_QIF_EMG_RMS_extension_sets_results",
        "source_table": "QIF_EMG_RMS_drift",
        "source_label": "QIF EMG RMS Drift",
        "include_drift_tokens": True,
    },
    "QIF_EMG_RMS_LEVELS": {
        "df_key": "MERGED_QIF_EMG_RMS_extension_sets_results",
        "source_table": "QIF_EMG_RMS_levels",
        "source_label": "QIF EMG RMS Levels",
        "exclude_drift_tokens": True,
        "include_terms": RMS_LEVEL_TERMS,
    },
    "QIF_EMG_RMS_NORMALISED_DRIFT": {
        "df_key": "MERGED_QIF_EMG_RMS_extension_sets_normalised_results",
        "source_table": "QIF_EMG_RMS_normalised_drift",
        "source_label": "QIF Normalised EMG RMS Drift",
        "include_drift_tokens": True,
    },
    "QIF_EMG_RMS_NORMALISED_LEVELS": {
        "df_key": "MERGED_QIF_EMG_RMS_extension_sets_normalised_results",
        "source_table": "QIF_EMG_RMS_normalised_levels",
        "source_label": "QIF Normalised EMG RMS Levels",
        "exclude_drift_tokens": True,
        "include_terms": RMS_LEVEL_TERMS,
    },
    "QIF_EMG_AUC_DRIFT": {
        "df_key": "MERGED_qif_emg_integral_auc_drift_summary",
        "source_table": "QIF_EMG_AUC_drift",
        "source_label": "QIF EMG AUC Drift",
        "include_drift_tokens": True,
    },
    "QIF_EMG_AUC_LEVELS": {
        "df_key": "MERGED_qif_emg_integral_auc_drift_summary",
        "source_table": "QIF_EMG_AUC_levels",
        "source_label": "QIF EMG AUC Levels",
        "exclude_drift_tokens": True,
        "include_terms": AUC_LEVEL_TERMS,
    },
    "QIF_EMG_PSD_LEVELS": {
        "df_key": "MERGED_QIF_EMG_PSD_results",
        "source_table": "QIF_EMG_PSD_levels",
        "source_label": "QIF EMG Power Spectrum Levels",
    },
    "QIF_EMG_PSD_DRIFT": {
        "df_key": "MERGED_QIF_psd_drift_analysis",
        "source_table": "QIF_EMG_PSD_drift",
        "source_label": "QIF EMG Power Spectrum Drift",
    },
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
    """Return a stable set token so Set 3, 3, and 3.0 match."""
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


def _data_columns(
    df: pd.DataFrame,
    *,
    channels: Optional[Sequence[str]] = None,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
    include_terms: Optional[Sequence[str]] = None,
    exclude_terms: Optional[Sequence[str]] = None,
    include_drift_tokens: bool = False,
    exclude_drift_tokens: bool = False,
) -> list[str]:
    columns = [col for col in df.columns if col not in NON_FEATURE_COLS]
    numeric_columns = [
        col
        for col in columns
        if pd.to_numeric(df[col], errors="coerce").notna().any()
    ]
    if channels:
        requested = tuple(str(channel).lower() for channel in channels)
        valid_channels = {channel.lower() for channel in EMG_CHANNELS}
        unknown = sorted(set(requested).difference(valid_channels))
        if unknown:
            raise ValueError(
                f"Unknown EMG channel(s): {unknown}. "
                f"Use one or more of: {EMG_CHANNELS}"
            )
        numeric_columns = [
            col for col in numeric_columns if any(channel in str(col).lower() for channel in requested)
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
    if include_terms:
        terms = tuple(str(item).lower() for item in include_terms)
        numeric_columns = [
            col for col in numeric_columns if any(term in str(col).lower() for term in terms)
        ]
    if exclude_terms:
        terms = tuple(str(item).lower() for item in exclude_terms)
        numeric_columns = [
            col for col in numeric_columns if not any(term in str(col).lower() for term in terms)
        ]
    if include_drift_tokens:
        tokens = tuple(str(item).lower() for item in DRIFT_TOKENS)
        numeric_columns = [
            col for col in numeric_columns if any(token in str(col).lower() for token in tokens)
        ]
    if exclude_drift_tokens:
        tokens = tuple(str(item).lower() for item in DRIFT_TOKENS)
        numeric_columns = [
            col for col in numeric_columns if not any(token in str(col).lower() for token in tokens)
        ]
    return numeric_columns


def _normalise_label(text: str) -> str:
    label = str(text)
    replacements = {
        "EMG_RMS": "EMG RMS",
        "EMG_": "EMG ",
        "_": " ",
        "Δ": "Delta ",
        "MPF": "Mean Power Frequency",
        "B1": "Band 1",
        "B2": "Band 2",
        "B3": "Band 3",
        "B4": "Band 4",
        "B5": "Band 5",
    }
    for old, new in replacements.items():
        label = label.replace(old, new)
    label = " ".join(label.split())
    label = label.replace("Delta 5", "Delta 5")
    label = label.replace("Delta 10", "Delta 10")
    label = label.replace("Delta Half", "Delta Half")
    return label


def _split_column(column: str) -> tuple[str, str, str]:
    """Return variable, metric, and display label from one imported EMG column."""
    text = str(column)
    if " - " in text:
        variable, metric = text.split(" - ", 1)
    elif "_" in text:
        parts = text.rsplit("_", 1)
        variable, metric = parts[0], parts[1]
    else:
        variable, metric = text, "Value"
    variable_label = _normalise_label(variable)
    metric_label = _normalise_label(metric)
    return variable_label, metric, metric_label


def wide_emg_table_to_long(
    df: pd.DataFrame,
    *,
    source_table: str,
    source_label: str,
    include_set_in_feature: bool = True,
    qif_set: Optional[object] = None,
    channels: Optional[Sequence[str]] = None,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
    include_terms: Optional[Sequence[str]] = None,
    exclude_terms: Optional[Sequence[str]] = None,
    include_drift_tokens: bool = False,
    exclude_drift_tokens: bool = False,
) -> pd.DataFrame:
    """Convert one imported wide EMG/PSD dataframe into tidy reliability features.

    qif_set can be None for all sets, a single value such as "Set 3" or 3,
    or a sequence such as ["Set 2", "Set 3"].
    """
    if df.empty:
        return pd.DataFrame()

    id_cols = _available_id_cols(df)
    qif_set_filter = _normalise_qif_set_filter(qif_set)
    data_columns = _data_columns(
        df,
        channels=channels,
        include_keywords=include_keywords,
        exclude_keywords=exclude_keywords,
        include_terms=include_terms,
        exclude_terms=exclude_terms,
        include_drift_tokens=include_drift_tokens,
        exclude_drift_tokens=exclude_drift_tokens,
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
            variable, metric, metric_label = _split_column(column)
            feature_label = f"{variable} {metric_label}".strip()
            if include_set_in_feature and set_id is not None:
                feature_label = f"Set {set_id} {feature_label}"

            out = _base_metadata(row, id_cols)
            out.update(
                {
                    "source_table": source_table,
                    "source_label": source_label,
                    "source_column": column,
                    "variable": variable,
                    "metric": metric,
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


def build_emg_features(
    dfs: Mapping[str, pd.DataFrame],
    *,
    source_config: Optional[Mapping[str, Mapping[str, str]]] = None,
    include_sources: Optional[Sequence[str]] = None,
    include_set_in_feature: bool = True,
    qif_set: Optional[object] = None,
    channels: Optional[Sequence[str]] = None,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
    include_terms: Optional[Sequence[str]] = None,
    exclude_terms: Optional[Sequence[str]] = None,
    include_drift_tokens: bool = False,
    exclude_drift_tokens: bool = False,
) -> pd.DataFrame:
    """Build tidy long EMG/PSD reliability features from imported Study 1 dataframes."""
    config = source_config or SOURCE_CONFIG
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
            wide_emg_table_to_long(
                dfs[df_key],
                source_table=meta["source_table"],
                source_label=meta["source_label"],
                include_set_in_feature=include_set_in_feature,
                qif_set=qif_set,
                channels=channels,
                include_keywords=include_keywords,
                exclude_keywords=exclude_keywords,
                include_terms=include_terms,
                exclude_terms=exclude_terms,
                include_drift_tokens=include_drift_tokens,
                exclude_drift_tokens=exclude_drift_tokens,
            )
        )

    if missing:
        raise KeyError(f"Missing imported EMG dataframe(s): {missing}")
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False).dropna(subset=["value"]).reset_index(drop=True)


def build_emg_component_features(
    dfs: Mapping[str, pd.DataFrame],
    component: str,
    *,
    include_set_in_feature: bool = True,
    qif_set: Optional[object] = None,
    channels: Optional[Sequence[str]] = None,
    include_keywords: Optional[Sequence[str]] = None,
    exclude_keywords: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Build one explicit EMG reliability component."""
    if component not in COMPONENT_CONFIG:
        raise KeyError(
            f"Unknown EMG component: {component!r}. "
            f"Use one of: {list(COMPONENT_CONFIG)}"
        )
    config = COMPONENT_CONFIG[component]
    df_key = config["df_key"]
    if df_key not in dfs:
        raise KeyError(f"Missing imported EMG dataframe: {df_key}")

    return wide_emg_table_to_long(
        dfs[df_key],
        source_table=config["source_table"],
        source_label=config["source_label"],
        include_set_in_feature=include_set_in_feature,
        qif_set=qif_set,
        channels=channels,
        include_keywords=include_keywords,
        exclude_keywords=exclude_keywords,
        include_terms=config.get("include_terms"),
        exclude_terms=config.get("exclude_terms"),
        include_drift_tokens=bool(config.get("include_drift_tokens", False)),
        exclude_drift_tokens=bool(config.get("exclude_drift_tokens", False)),
    ).dropna(subset=["value"]).reset_index(drop=True)


def build_all_emg_components(
    dfs: Mapping[str, pd.DataFrame],
    *,
    components: Optional[Sequence[str]] = None,
    include_set_in_feature: bool = True,
    qif_set: Optional[object] = None,
    channels: Optional[Sequence[str]] = None,
) -> dict[str, pd.DataFrame]:
    """Build all requested EMG reliability components as separate tidy tables."""
    selected = list(components or COMPONENT_CONFIG.keys())
    return {
        component: build_emg_component_features(
            dfs,
            component,
            include_set_in_feature=include_set_in_feature,
            qif_set=qif_set,
            channels=channels,
        )
        for component in selected
    }


def emg_feature_inventory(emg_long: pd.DataFrame) -> pd.DataFrame:
    """Summarise EMG feature coverage by source, variable, metric, set, and visit."""
    if emg_long.empty:
        return emg_long.copy()
    group_cols = [
        col
        for col in ["source_table", "source_label", "feature_key", "feature", "variable", "metric_label", "set_id", "visit"]
        if col in emg_long.columns
    ]
    return (
        emg_long.groupby(group_cols, dropna=False)
        .agg(
            n_rows=("value", "size"),
            n_participants=("name_code", "nunique"),
            mean=("value", "mean"),
            sd=("value", "std"),
        )
        .reset_index()
    )


def save_emg_outputs(
    emg_long: pd.DataFrame,
    output_dir: str | Path,
    *,
    prefix: str = "emg",
) -> None:
    """Save EMG long features and inventory."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    long_path = out_dir / f"{prefix}_features_long.csv"
    inventory_path = out_dir / f"{prefix}_feature_inventory.csv"

    emg_long.to_csv(long_path, index=False)
    emg_feature_inventory(emg_long).to_csv(inventory_path, index=False)

    print(f"Saved EMG long features: {long_path}")
    print(f"Saved EMG feature inventory: {inventory_path}")
