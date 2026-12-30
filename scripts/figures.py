"""The figures used in the README and the report."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BLUE, ORANGE = "#2a78d6", "#eb6834"  # checked for colour-blind readers
INK, MUTED, GRID = "#191919", "#5c5c5c", "#e4e4e4"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
})


def _save(figure, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def class_balance_figure(counts, path):
    """Bars with the number of records of each class in each split."""
    figure, axis = plt.subplots(figsize=(6.8, 3.4))
    width = 0.36
    for offset, column, colour, label in (
        (-width / 2 - 0.01, "no_failure", BLUE, "No failure (0)"),
        (width / 2 + 0.01, "failure", ORANGE, "Failure (1)"),
    ):
        bars = axis.bar([i + offset for i in range(len(counts))], counts[column],
                        width, color=colour, label=label)
        axis.bar_label(bars, [f"{v:,}" for v in counts[column]], padding=2, color=INK)
    axis.set_xticks(range(len(counts)), [s.capitalize() for s in counts["split"]])
    axis.set_ylabel("Records")
    axis.set_ylim(0, counts["no_failure"].max() * 1.12)
    axis.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="upper right")
    _save(figure, path)


def torque_speed_figure(train, path):
    """Torque against rotational speed, training records only."""
    figure, axis = plt.subplots(figsize=(6.8, 4.2))
    normal, failed = train[train["failure"] == 0], train[train["failure"] == 1]
    axis.scatter(normal["rotational_speed_rpm"], normal["torque_nm"], s=8, alpha=0.25,
                 color=BLUE, linewidths=0, label=f"No failure ({len(normal):,})")
    axis.scatter(failed["rotational_speed_rpm"], failed["torque_nm"], s=26, marker="^",
                 color=ORANGE, edgecolors="white", linewidths=0.5,
                 label=f"Failure ({len(failed):,})")
    axis.set_xlabel("Rotational speed (rpm)")
    axis.set_ylabel("Torque (Nm)")
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    legend = axis.legend(frameon=False, loc="upper right")
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    _save(figure, path)


def confusion_figure(m, path):
    """The four cells of the confusion matrix, with their meaning."""
    figure, axis = plt.subplots(figsize=(5.4, 3.6))
    cells = [
        (0, 1, m["tn"], "Correct: no failure", "#cce3fd"),
        (1, 1, m["fp"], "False alarm", "#fbdccd"),
        (0, 0, m["fn"], "Missed failure", "#fbdccd"),
        (1, 0, m["tp"], "Correct: failure", "#cce3fd"),
    ]
    for x, y, count, meaning, colour in cells:
        axis.add_patch(plt.Rectangle((x, y), 0.98, 0.98, color=colour))
        axis.text(x + 0.49, y + 0.57, f"{count:,}", ha="center", va="center",
                  fontsize=20, color=INK)
        axis.text(x + 0.49, y + 0.27, meaning, ha="center", va="center", color=INK)
    axis.set_xlim(0, 2)
    axis.set_ylim(0, 2)
    axis.set_xticks([0.49, 1.49], ["No failure (0)", "Failure (1)"])
    axis.set_yticks([0.49, 1.49], ["Failure (1)", "No failure (0)"])
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    _save(figure, path)


def workflow_figure(path):
    """Steps from data preparation to inference."""
    figure, axis = plt.subplots(figsize=(7.8, 4.4))
    boxes = {
        "data": (0.0, 3, "UCI dataset\n10,000 records\nchecksum recorded"),
        "prep": (2.65, 3, "Checks, split 70/15/15\nencode Type\n(learned on training)"),
        "s3": (5.3, 3, "Amazon S3\ntraining and\nvalidation files"),
        "train": (7.95, 3, "SageMaker\ntraining job\nXGBoost 3.0-5"),
        "pack": (7.95, 1.5, "Saved model package\nmodel, features,\nthreshold, versions"),
        "freeze": (5.3, 1.5, "Validation scores\nchoose threshold,\nthen freeze"),
        "endpoint": (5.3, 0.0, "SageMaker\nreal-time endpoint\n(deleted after use)"),
        "client": (2.65, 0.0, "Python client\nchecks, encodes,\norders the inputs"),
        "user": (0.0, 0.0, "Technician\nsix readings in,\nclass and version out"),
        "test": (2.65, 1.5, "Locked test set\nopened only\nafter the freeze"),
    }
    cloud = {"s3", "train", "endpoint"}
    for name, (x, y, text) in boxes.items():
        axis.add_patch(FancyBboxPatch(
            (x, y), 2.25, 1.0, boxstyle="round,pad=0,rounding_size=0.08", linewidth=1.2,
            edgecolor=ORANGE if name in cloud else BLUE,
            facecolor="#fdf1eb" if name in cloud else "#eef5fd"))
        axis.text(x + 1.125, y + 0.5, text, ha="center", va="center", fontsize=8, color=INK)

    def arrow(start, end, style="-|>"):
        axis.annotate("", xy=end, xytext=start,
                      arrowprops={"arrowstyle": style, "color": MUTED, "linewidth": 1.3})

    arrow((2.28, 3.5), (2.62, 3.5))
    arrow((4.93, 3.5), (5.27, 3.5))
    arrow((7.58, 3.5), (7.92, 3.5))
    arrow((9.07, 2.98), (9.07, 2.52))
    arrow((7.92, 2.0), (7.58, 2.0), "<|-|>")
    arrow((8.5, 1.48), (7.58, 0.75))
    arrow((3.77, 2.98), (3.77, 2.52))
    arrow((3.77, 1.48), (3.77, 1.02))
    arrow((4.93, 0.5), (5.27, 0.5), "<|-|>")
    arrow((2.28, 0.5), (2.62, 0.5), "<|-|>")
    axis.plot([0.0], [2.2], marker="s", color=BLUE, markersize=8)
    axis.text(0.18, 2.2, "Project step", va="center", fontsize=8, color=INK)
    axis.plot([0.0], [1.85], marker="s", color=ORANGE, markersize=8)
    axis.text(0.18, 1.85, "AWS service", va="center", fontsize=8, color=INK)
    axis.set_xlim(-0.1, 10.3)
    axis.set_ylim(-0.1, 4.1)
    axis.axis("off")
    _save(figure, path)
