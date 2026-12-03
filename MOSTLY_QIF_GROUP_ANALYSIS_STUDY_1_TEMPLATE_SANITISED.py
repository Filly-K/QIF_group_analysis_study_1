# %%
# ==========================================================
# MOSTLY_QIF_GROUP_ANALYSIS.ipynb
# Group-level merging and analysis for Study 1
# ==========================================================

# ------------------------------------------------------------------------------
# 1️⃣ Define environment paths and imports
# ------------------------------------------------------------------------------

import sys, os

# Define absolute path to source code directory (where the modules are)
source_code_path = os.environ.get("QIF_SOURCE_CODE", "./source_code")

# Add to Python import search path if not already there
if source_code_path not in sys.path:
    sys.path.append(source_code_path)
    print(f"✅ Added source_code path: {source_code_path}")
else:
    print("🔁 source_code path already in sys.path")

# %%
# ------------------------------------------------------------------------------
# 2️⃣ Core imports and dynamic module reloads
# ------------------------------------------------------------------------------

import importlib
import pandas as pd
import pingouin as pg
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

# --- Import and reload custom modules from source_code ---
import MOSTLY_QIF_RESULTS_LOADER as qif_loader
import MOSTLY_QIF_RESULTS_COMBINER as qif_combiner
import MOSTLY_QIF_TOTALS_STATS as totals
import MOSTLY_QIF_MVDC_ANALYSIS as mvdc_analysis
import MOSTLY_QIF_MVDC_LOADER as mvdc_loader
import MOSTLY_QIF_MVDC_STATS as mvdc_stats
import MOSTLY_QIF_MVIC_ANALYSIS as mvic_analysis
import MOSTLY_QIF_MVIC_LOADER as mvic_loader
import MOSTLY_QIF_MVIC_STATS as mvic_stats
import MOSTLY_QIF_UT_LOADER as ut_loader
import MOSTLY_QIF_UT_ANALYSIS as ut_analysis
import MOSTLY_QIF_UT_STATS as ut_stats

importlib.reload(qif_loader)
importlib.reload(qif_combiner)
importlib.reload(totals)
importlib.reload(mvdc_analysis)
importlib.reload(mvdc_loader)
importlib.reload(mvdc_stats)
importlib.reload(mvic_analysis)
importlib.reload(mvic_loader)
importlib.reload(mvic_stats)
importlib.reload(ut_analysis)
importlib.reload(ut_loader)
importlib.reload(ut_stats)


print("✅ QIF modules reloaded successfully.")

# %%
# ----------------------------------------------------------
# 1. Define paths and participant selection
# ----------------------------------------------------------
base_path = os.environ.get("QIF_DATA_ROOT", "./data")
group_path = os.path.join(base_path, "group_results")

# Choose participants (None = all)
participant_ids = None  # Set your intended local participant selection; None loads all.


# ----------------------------------------------------------
# 2. Define CSV files of interest by folder type
# ----------------------------------------------------------
qif_targets = {
    'fatigue': [
        'QIF_total_torque_results_WITH_LM_norm.csv',
        'QIF_%VA_results.csv'
    ],
    'MVDC': [
        'QIF_MVDC_results.csv'
    ],
    'MVIC': [
        'QIF_MVIC_results_full.csv'
    ],
    'ITT': [
        'QIF_db_10_db_100_results.csv'
    ],
    'UT': [
        'UT_results_full.csv'
    ]
}

# %%
for folder, csv_list in qif_targets.items():
    print(f"\n🔹 Processing folder: {folder}")

    results = qif_loader.load_qif_study2_results(
        base_path=base_path,
        participant_ids=participant_ids,
        csv_targets=csv_list,
        verbose=False
    )

    qif_combiner.combine_qif_results(results, group_path)

# %%
# Check how many loaded CSVs are inside the results dictionary
for folder, csv_list in qif_targets.items():
    print(f"\n🔹 Checking folder: {folder}")

    results = qif_loader.load_qif_study2_results(
        base_path=base_path,
        participant_ids=participant_ids,
        csv_targets=csv_list,
        verbose=False
    )

    total_found = 0
    for cond in results:
        for pid in results[cond]:
            for subfolder in results[cond][pid]:
                for csv_name in results[cond][pid][subfolder]:
                    total_found += 1
                    print(f"{cond}/{pid}/{subfolder}/{csv_name}")
    print(f"👉 Total CSVs loaded for {folder}: {total_found}")

# %%
# Load file (assign its source)
path = os.path.join(base_path, 'group_results/fatigue/Group_QIF_total_torque_results_WITH_LM_norm.csv')
df_total_torque = pd.read_csv(path)
df_total_torque._source = path  # attach path for auto folder detection

save_root = os.path.join(base_path, 'group_stats')

df_total_torque

# %%
# 1️⃣ Descriptive stats
desc = totals.summarize_totals(df_total_torque, save_dir=save_root)

# %%
# 2️⃣ Normality
normality_df = totals.check_normality(df_total_torque, save_dir=save_root)

# %%
# 3️⃣ Inferential stats + plots
results_df = totals.compare_conditions_totals(df_total_torque, save_dir=save_root)

# %%
# ------------------------------------------------------------
# 2️⃣ Run MVDC loader → calls analysis automatically
# ------------------------------------------------------------
df_mvdc_loss = mvdc_loader.run_mvdc_loss_analysis()

# Optional: check output structure
print(f"\n✅ Processed MVDC loss file shape: {df_mvdc_loss.shape}")
display(df_mvdc_loss.head())

# %%
# ------------------------------------------------------------
# 2️⃣ Run MVDC Stats
# ------------------------------------------------------------
input_loss_file = os.path.join(base_path, 'group_results/MVDC/Group_QIF_MVDC_loss_results.csv')
save_root = os.path.join(base_path, 'group_stats/MVDC')

df_in = pd.read_csv(input_loss_file)
df_in = df_in[df_in["Variable"] != "Baseline Torque (Nm)"]

results_mvdc_stats = mvdc_stats.analyze_mvdc_stats(
    df=df_in,
    save_dir=save_root,
    show_plots=True,
    show_tables=True
)

# %%
# Define path to your group-level MVDC results file
df_raw = pd.read_csv(
    os.path.join(base_path, 'group_results/MVDC/Group_QIF_MVDC_results.csv')
)

print(f"✅ Loaded MVDC raw data: {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")

# %%
mvdc_stats.analyze_mvdc_baseline(
    df_mvdc=df_raw,
    save_dir=os.path.join(base_path, 'group_stats/MVDC')
)

# %%
# 1️⃣ Generate MVIC loss metrics
df_mvic_loss = mvic_loader.run_mvic_loss_analysis()

# %%
# 2️⃣ Analyze baseline
save_dir = os.path.join(base_path, 'group_stats/MVIC')
os.makedirs(save_dir, exist_ok=True)

df_mvic_raw = pd.read_csv(
    os.path.join(base_path, 'group_results/MVIC/Group_QIF_MVIC_results_full.csv')
)
mvic_stats.analyze_mvic_baseline(df_mvic_raw, save_dir=os.path.join(base_path, 'group_stats/MVIC'))

# %%
# 3️⃣ Analyze loss metrics
mvic_stats.analyze_mvic_stats(df_mvic_loss, save_dir=os.path.join(base_path, 'group_stats/MVIC'))

# %%
# 1️⃣ Load
df_ut_raw = ut_loader.load_ut_results(
    os.path.join(base_path, 'group_results/UT/Group_UT_results_full.csv')
)

# %%
# 2️⃣ Analyze loss metrics
df_ut_loss = ut_analysis.compute_ut_loss_metrics(
    df_ut_raw,
    set_col="MVIC Set",  # 👈 this is the correct one!
    save_path=os.path.join(base_path, 'group_results/UT/Group_QIF_UT_loss_results.csv')
)

# %%
# 3️⃣ Stats
ut_stats.analyze_ut_baseline(
    df_ut_raw,
    set_col="MVIC Set",  # 👈 fix here
    save_dir=os.path.join(base_path, 'group_stats/UT')
)

ut_stats.analyze_ut_stats(
    df_ut_raw,
    set_col="MVIC Set",  # 👈 fix here
    save_dir=os.path.join(base_path, 'group_stats/UT')
)

# %%

