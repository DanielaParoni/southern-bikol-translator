
from pathlib import Path
import argparse
import hashlib
import json

import pandas as pd
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()

parser.add_argument(
    "--run-dir",
    required=True,
    type=Path
)

cli = parser.parse_args()

run = cli.run_dir.resolve()

assert run.is_dir(), f"Directory not found: {run}"

config = json.loads(
    (run / "configuration.json").read_text()
)

fingerprint = hashlib.sha256(
    b"".join(
        (run / "dataset" / f"{name}.csv").read_bytes()
        for name in ["train", "validation", "test"]
    )
).hexdigest()

assert config["dataset_sha256"] == fingerprint

history = pd.read_csv(
    run / "training_history.csv"
)

benchmark = pd.read_csv(
    run / "inference_smoke_test.csv"
)

splits = pd.read_csv(
    run / "dataset/split_summary.csv"
)

# Extract training metrics
train = history.dropna(subset=["loss"])
val = history.dropna(subset=["eval_loss"])
lr = history.dropna(subset=["learning_rate"])

# Summarize inference benchmark
summary = benchmark.groupby("Mode")[
    ["Latency_ms", "Model_memory_MB"]
].mean().loc[["FP16", "INT8"]]

# Calculate memory reduction
memory_reduction = 100 * (
    1 - summary.loc["INT8", "Model_memory_MB"]
    / summary.loc["FP16", "Model_memory_MB"]
)

# Calculate latency ratio
latency_ratio = (
    summary.loc["INT8", "Latency_ms"]
    / summary.loc["FP16", "Latency_ms"]
)

colors = ["#2563EB", "#0D9488"]

# Create six-panel dashboard
fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10),
    layout="constrained"
)

fig.suptitle(
    "PHASE 2 — MODEL FINE-TUNING & PEFT OPTIMIZATION",
    fontsize=20,
    fontweight="bold"
)

# 1. Training and validation loss
ax = axes[0, 0]

ax.plot(
    train["epoch"],
    train["loss"],
    marker="o",
    markersize=4,
    color=colors[0],
    label="Training Loss"
)

ax.plot(
    val["epoch"],
    val["eval_loss"],
    marker="o",
    markersize=4,
    color=colors[1],
    label="Validation Loss"
)

ax.set_title("Training and Validation Loss")
ax.set_xlabel("Recorded Epoch")
ax.set_ylabel("Loss")
ax.legend()
ax.grid(alpha=0.2)

# 2. Learning rate schedule
ax = axes[0, 1]

ax.plot(
    lr["step"],
    lr["learning_rate"],
    color=colors[0],
    marker="."
)

ax.set_title("Learning Rate Schedule (Logged)")
ax.set_xlabel("Optimization Step")
ax.set_ylabel("Learning Rate")

ax.ticklabel_format(
    axis="y",
    style="sci",
    scilimits=(0, 0)
)

ax.grid(alpha=0.2)

# 3. Dataset distribution
ax = axes[0, 2]

ax.pie(
    splits["Pairs"],
    labels=splits["Split"],
    autopct="%1.1f%%",
    startangle=90,
    colors=["#2563EB", "#0D9488", "#D97706"],
    wedgeprops={
        "width": 0.45,
        "edgecolor": "white"
    }
)

ax.text(
    0, 0,
    f"{splits['Pairs'].sum():,}\nPairs",
    ha="center",
    va="center",
    fontsize=17,
    fontweight="bold"
)

ax.set_title("Dataset Distribution")

# 4. Model memory comparison
ax = axes[1, 0]

bars = ax.bar(
    summary.index,
    summary["Model_memory_MB"],
    color=colors
)

ax.bar_label(
    bars,
    fmt="%.2f MB",
    padding=5
)

ax.set_ylim(
    0,
    summary["Model_memory_MB"].max() * 1.25
)

ax.set_title("Model Memory Footprint")
ax.set_ylabel("Memory (MB)")
ax.grid(axis="y", alpha=0.2)

# 5. Inference latency comparison
ax = axes[1, 1]

bars = ax.bar(
    summary.index,
    summary["Latency_ms"],
    color=colors
)

ax.bar_label(
    bars,
    fmt="%.2f ms",
    padding=5
)

ax.axhline(
    300,
    color="#B45309",
    linestyle="--",
    label="300 ms Target"
)

ax.set_ylim(
    0,
    max(300, summary["Latency_ms"].max()) * 1.25
)

ax.set_title("Average Generation Latency")
ax.set_ylabel("Latency (ms)")
ax.legend()
ax.grid(axis="y", alpha=0.2)

# 6. Training configuration summary
ax = axes[1, 2]
ax.axis("off")

summary_data = [
    ["Base Model", "NLLB-200 600M"],

    ["Configured Epochs",
     config["epochs"]],

    ["Recorded Epoch",
     f"{config['recorded_epoch']:.3f}"],

    ["Completed Steps",
     config["completed_steps"]],

    ["LoRA Rank",
     config["rank"]],

    ["LoRA Alpha",
     config["alpha"]],

    ["Dropout",
     config["dropout"]],

    ["Learning Rate",
     config["learning_rate"]],

    ["Best Validation Loss",
     f"{config['best_validation_loss']:.6f}"],

    ["Adapter Size",
     f"{config['adapter_weight_MB']:.2f} MB"],

    ["INT8 Memory Reduction",
     f"{memory_reduction:.2f}%"],

    ["INT8 Latency Ratio",
     f"{latency_ratio:.2f}x"]
]

table = ax.table(
    cellText=summary_data,
    colLabels=["Parameter", "Result"],
    cellLoc="left",
    loc="center",
    colWidths=[0.60, 0.40]
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.5)

# Apply table formatting
for (row, col), cell in table.get_celld().items():

    cell.set_edgecolor("#E2E8F0")

    if row == 0:

        cell.set_facecolor("#1E3A5F")

        cell.set_text_props(
            color="white",
            weight="bold"
        )

    elif row % 2 == 0:

        cell.set_facecolor("#F1F5F9")

    else:

        cell.set_facecolor("white")

ax.set_title("Training Performance Summary")

# Benchmark methodology note
fig.supxlabel(
    "Benchmark: 5 validation sentences per mode, "
    "5 timed generations per sentence. "
    "Memory represents model footprint, "
    "not peak GPU usage.",
    fontsize=10
)

# Save high-resolution visualization
output = run / "phase2_summary_visualization.png"

fig.savefig(
    output,
    dpi=300,
    bbox_inches="tight"
)

# Display visualization
plt.show()
plt.close(fig)

# Verify saved visualization
assert output.is_file(), (
    "Visualization was not saved."
)

assert output.stat().st_size > 0, (
    "Visualization is empty."
)

# Final verification summary
print("\nFINAL SUMMARY VISUALIZATION COMPLETE")
print("-" * 60)
print("Training directory:", run.name)
print("Dataset fingerprint verification: PASSED")
print("Visualization saved:", output.name)
print("File exists:", output.is_file())
print(f"File size: {output.stat().st_size / 1024:.2f} KB")
print("Saved location:", output)
print("-" * 60)
print("Ready for final deliverables export.")