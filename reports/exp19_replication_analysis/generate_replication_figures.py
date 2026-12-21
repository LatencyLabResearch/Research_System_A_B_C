from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# 1. Input and output paths
# ============================================================

ROOT = Path(__file__).resolve().parent

INPUT = ROOT / "trial_prediction_diagnostics.csv"

OUTPUT = ROOT / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Load and validate the comparison data
# ============================================================

df = pd.read_csv(INPUT)

required_columns = [
    "Trial",
    "MatchedRecords",
    "ActualMeanMs",
    "PredictedMeanMs",
    "ActualSDMs",
    "PredictedSDMs",
    "MeanBiasMs",
    "MAE",
    "RMSE",
    "ConstantMeanBaselineRMSE",
    "R2",
]

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

for column in required_columns:
    df[column] = pd.to_numeric(df[column], errors="raise")

df = df.sort_values("Trial").reset_index(drop=True)

if df["Trial"].tolist() != [1, 2]:
    raise ValueError("Expected exactly Trial 1 and Trial 2.")

if not np.isfinite(df[required_columns].to_numpy()).all():
    raise ValueError("Non-finite values detected.")

if (df["MatchedRecords"] <= 0).any():
    raise ValueError("No valid matched records.")

labels = ["Trial 1", "Trial 2"]

x = np.arange(len(labels))

TRIAL_COLORS = ["#2563eb", "#f59e0b"]

ACTUAL_COLOR = "#2563eb"

PREDICTED_COLOR = "#f59e0b"

BASELINE_COLOR = "#64748b"

MODEL_COLOR = "#16a34a"


# ============================================================
# 3. Common figure settings
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})


def style_axes(ax):

    ax.set_axisbelow(True)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25
    )


def save_figure(fig, name):

    fig.tight_layout(rect=[0, 0.035, 1, 1])

    fig.savefig(
        OUTPUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    fig.savefig(
        OUTPUT / f"{name}.pdf",
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Saved: {name}")


def annotate_bars(ax, bars, decimals=2):

    ax.bar_label(
        bars,
        fmt=f"%.{decimals}f",
        padding=4,
        fontsize=10
    )


def add_footer(fig):

    fig.text(
        0.5,
        0.01,
        "System C | Exp-19 | CU model | "
        "Supplementary replication analysis",
        ha="center",
        fontsize=8,
        color="#64748b"
    )


def grouped_trial_chart(
    first_column,
    second_column,
    first_label,
    second_label,
    first_color,
    second_color,
    title,
    ylabel,
    filename
):

    fig, ax = plt.subplots(figsize=(8, 5))

    width = 0.32

    first = ax.bar(
        x - width / 2,
        df[first_column],
        width,
        label=first_label,
        color=first_color
    )

    second = ax.bar(
        x + width / 2,
        df[second_column],
        width,
        label=second_label,
        color=second_color
    )

    ax.set_xticks(x, labels)

    ax.set_ylabel(ylabel)

    ax.set_title(title, fontweight="bold")

    maximum = max(
        df[first_column].max(),
        df[second_column].max()
    )

    ax.set_ylim(0, maximum * 1.25)

    annotate_bars(ax, first)
    annotate_bars(ax, second)

    ax.legend()

    style_axes(ax)

    add_footer(fig)

    save_figure(fig, filename)


# ============================================================
# R01 - R-squared comparison
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    labels,
    df["R2"],
    color=TRIAL_COLORS,
    width=0.48
)

ax.axhline(
    0,
    color="black",
    linewidth=1,
    linestyle="--",
    label="Constant-mean baseline (R² = 0)"
)

ax.set_title(
    "Coefficient of Determination (R²)",
    fontweight="bold"
)

ax.set_ylabel("R²")

lower = min(0, df["R2"].min())
upper = max(0, df["R2"].max())
span = max(upper - lower, 0.1)

ax.set_ylim(
    lower - span * 0.20,
    upper + span * 0.20
)

annotate_bars(ax, bars, decimals=4)

ax.legend(loc="lower right")

style_axes(ax)

add_footer(fig)

save_figure(fig, "R01_r_squared_comparison")


# ============================================================
# R02 - MAE and RMSE comparison
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

metrics = ["MAE", "RMSE"]

positions = np.arange(len(metrics))

width = 0.32

for i, trial in df.iterrows():

    offset = (i - 0.5) * width

    bars = ax.bar(
        positions + offset,
        [trial["MAE"], trial["RMSE"]],
        width,
        color=TRIAL_COLORS[i],
        label=f"Trial {int(trial['Trial'])}"
    )

    annotate_bars(ax, bars)

ax.set_xticks(positions, metrics)

ax.set_ylabel("Prediction error (ms)")

ax.set_ylim(
    0,
    df[["MAE", "RMSE"]].to_numpy().max() * 1.25
)

ax.set_title(
    "Absolute Prediction Error Comparison",
    fontweight="bold"
)

ax.legend()

style_axes(ax)

add_footer(fig)

save_figure(fig, "R02_mae_rmse_comparison")


# ============================================================
# R03 - Actual vs predicted mean latency
# ============================================================

grouped_trial_chart(
    first_column="ActualMeanMs",
    second_column="PredictedMeanMs",
    first_label="Actual mean latency",
    second_label="Predicted mean latency",
    first_color=ACTUAL_COLOR,
    second_color=PREDICTED_COLOR,
    title="Actual vs Predicted Mean Latency",
    ylabel="Mean latency (ms)",
    filename="R03_actual_predicted_mean"
)


# ============================================================
# R04 - Actual vs predicted standard deviation
# ============================================================

grouped_trial_chart(
    first_column="ActualSDMs",
    second_column="PredictedSDMs",
    first_label="Actual standard deviation",
    second_label="Predicted standard deviation",
    first_color=ACTUAL_COLOR,
    second_color=PREDICTED_COLOR,
    title="Actual vs Predicted Latency Variability",
    ylabel="Standard deviation (ms)",
    filename="R04_actual_predicted_std"
)


# ============================================================
# R05 - Mean prediction bias
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    labels,
    df["MeanBiasMs"],
    color=TRIAL_COLORS,
    width=0.48
)

ax.axhline(
    0,
    color="black",
    linewidth=1,
    linestyle="--"
)

ax.set_title(
    "Mean Prediction Bias",
    fontweight="bold"
)

ax.set_ylabel("Predicted - actual latency (ms)")

lower = min(0, df["MeanBiasMs"].min())
upper = max(0, df["MeanBiasMs"].max())
span = max(upper - lower, 0.1)

ax.set_ylim(
    lower - span * 0.10,
    upper + span * 0.25
)

annotate_bars(ax, bars)

style_axes(ax)

add_footer(fig)

save_figure(fig, "R05_mean_prediction_bias")


# ============================================================
# R06 - Model vs constant-mean baseline
# ============================================================

grouped_trial_chart(
    first_column="ConstantMeanBaselineRMSE",
    second_column="RMSE",
    first_label="Retrospective constant-mean baseline",
    second_label="XGBoost CU model",
    first_color=BASELINE_COLOR,
    second_color=MODEL_COLOR,
    title="Model RMSE vs Constant-Mean Baseline",
    ylabel="RMSE (ms)",
    filename="R06_model_vs_baseline_rmse"
)


# ============================================================
# 4. Generate the replication summary
# ============================================================

trial1 = df.iloc[0]

trial2 = df.iloc[1]


def percentage_change(old, new):

    return 100 * (new - old) / old


summary = [
    "SYSTEM C - EXP-19 REPLICATION ANALYSIS",
    "=" * 55,
    "",
    df.to_string(index=False),
    "",
    "CHANGES FROM TRIAL 1 TO TRIAL 2",
    "",
    f"MAE change: "
    f"{percentage_change(trial1.MAE, trial2.MAE):.2f}%",

    f"RMSE change: "
    f"{percentage_change(trial1.RMSE, trial2.RMSE):.2f}%",

    f"Actual standard deviation change: "
    f"{percentage_change(trial1.ActualSDMs, trial2.ActualSDMs):.2f}%",

    f"Mean bias change: "
    f"{percentage_change(trial1.MeanBiasMs, trial2.MeanBiasMs):.2f}%",

    f"Absolute R2 change: "
    f"{trial2.R2 - trial1.R2:.4f}",

    "",
    "INTERPRETATION",
    "",
    "Both trials produced negative R2 values.",
    "Trial 2 produced a higher R2 despite increased MAE and RMSE.",
    "Actual latency variability increased between trials.",
    "Mean prediction bias decreased.",
    "",
    "The constant-mean baseline is a retrospective benchmark,",
    "not a deployed real-time predictor.",
    "",
    "Trial 1 remains the primary comparative experiment.",
    "Trial 2 is retained as a supplementary replication.",
    "Neither trial should be discarded based on R2.",
    "",
    "Two trials are insufficient to establish statistical significance.",
    "",
    "Original comparative reports are not modified by this script."
]

(ROOT / "replication_summary.txt").write_text(
    "\n".join(summary),
    encoding="utf-8"
)

print("\nReplication analysis completed.")
print(f"Output directory: {OUTPUT}")