"""Render the verified confusion matrices for a presentation slide."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OFFICIAL_LABELS = ("EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER")
AXIS_LABELS = ("EQ", "FWD", "BWD", "NEG")
TRACKS = ("English", "Spanish", "Basque", "Multilingual")
AUDIT = Path("outputs/round3_audit")


figure, axes = plt.subplots(2, 2, figsize=(12.8, 7.2), layout="constrained")
figure.get_layout_engine().set(w_pad=0.16, h_pad=0.12)
figure.suptitle(
    "DiCo-NLI Round 3 · Dev set confusion matrices",
    fontsize=17, weight="bold", color="#172638",
)
for track, (track_name, axis) in enumerate(zip(TRACKS, axes.flat), start=1):
    counts = [[0] * 4 for _ in range(4)]
    for seed in (42, 43, 44):
        with (AUDIT / f"track{track}" / f"seed{seed}" / "confusion_matrix.csv").open(
            encoding="utf-8", newline=""
        ) as source:
            by_label = {row["gold_label"]: row for row in csv.DictReader(source)}
        for gold_index, gold in enumerate(OFFICIAL_LABELS):
            for pred_index, predicted in enumerate(OFFICIAL_LABELS):
                counts[gold_index][pred_index] += int(by_label[gold][predicted])

    rates = [[100 * count / sum(row) for count in row] for row in counts]
    heatmap = axis.imshow(rates, vmin=0, vmax=100, cmap="Blues", aspect="auto")
    axis.set_title(f"Track {track} · {track_name}", loc="left", fontsize=13, weight="bold")
    axis.set_xticks(range(4), AXIS_LABELS)
    axis.set_yticks(range(4), AXIS_LABELS)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("Gold label")
    axis.tick_params(length=0, pad=6)
    for edge in axis.spines.values():
        edge.set_visible(False)
    for row_index, row in enumerate(rates):
        for col_index, rate in enumerate(row):
            axis.text(col_index, row_index, f"{rate:.1f}%", ha="center", va="center",
                      color="white" if rate >= 55 else "#162639", fontsize=12)

figure.supxlabel(
    "Percentages are calculated within each gold label across seeds 42, 43 and 44.\n"
    "EQ: equivalence   ·   FWD: forward entailment   ·   BWD: backward entailment   ·   NEG: negative other",
    fontsize=10, color="#334155", linespacing=1.4,
)
colorbar = figure.colorbar(heatmap, ax=axes, shrink=0.85, aspect=30, pad=0.025)
colorbar.set_ticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
figure.savefig("outputs/round3_confusion_matrices.png", dpi=180, facecolor="white")
