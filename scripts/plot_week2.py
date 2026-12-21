"""Plots the Week 2 report figures from the week2_check outputs.

Usage: python scripts/plot_week2.py [output/week2]
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = "#257de0", "#f47230"
BAND = "#b6d5f8"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
LEVEL_ITERATIONS = [(2, 4), (1, 5), (0, 10)]  # (pyramid level, iterations), coarse to fine

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK_2, "axes.edgecolor": GRID,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
})


def plot_energy(out: Path) -> None:
    rmse = defaultdict(list)  # global iteration index -> RMSE over all valid frames
    offset = {}
    start = 0
    for level, n in LEVEL_ITERATIONS:
        offset[level] = start
        start += n
    with open(out / "icp_stats.csv") as f:
        for row in csv.DictReader(f):
            if row["valid"] == "1":
                idx = offset[int(row["level"])] + int(row["iteration"])
                rmse[idx].append(float(row["rmse_m"]) * 1000.0)

    x = np.array(sorted(rmse))
    q25, med, q75 = (np.array([np.percentile(rmse[i], p) for i in x]) for p in (25, 50, 75))

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.fill_between(x, q25, q75, color=BAND, linewidth=0)
    ax.plot(x, med, color=BLUE, marker="o", markersize=4)
    for level, n in LEVEL_ITERATIONS:
        lo = offset[level]
        if lo > 0:
            ax.axvline(lo - 0.5, color=INK_2, linewidth=1, linestyle=":")
        ax.text(lo + (n - 1) / 2, 1.02, f"level {level}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", color=INK_2)
    ax.set_xlabel("ICP iteration (coarse to fine)")
    ax.set_ylabel("Point-to-plane RMSE (mm)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i + 1) for i in x], fontsize=8)
    n_frames = len(rmse[x[0]])
    ax.set_title(f"Median over {n_frames} frames, band = interquartile range",
                 fontsize=9, color=INK_2, loc="left", pad=18)
    fig.tight_layout()
    fig.savefig(out / "icp_energy.png", dpi=200)
    plt.close(fig)


def load_trajectory(path: Path) -> np.ndarray:
    return np.loadtxt(path)[:, :4]  # timestamp, tx, ty, tz


def plot_trajectory(out: Path) -> None:
    gt = load_trajectory(out / "trajectory_gt.txt")
    icp = load_trajectory(out / "trajectory_icp.txt")
    t0 = gt[0, 0]

    fig, axes = plt.subplots(3, 1, figsize=(6.4, 5.2), sharex=True)
    for ax, col, name in zip(axes, (1, 2, 3), "xyz"):
        ax.plot(gt[:, 0] - t0, gt[:, col], color=BLUE, label="Ground truth")
        ax.plot(icp[:, 0] - t0, icp[:, col], color=ORANGE, label="Frame-to-frame ICP")
        ax.set_ylabel(f"{name} (m)")
    axes[0].legend(loc="upper left", ncol=2, frameon=False, fontsize=9)
    axes[-1].set_xlabel("Time (s)")
    fig.align_ylabels(axes)
    fig.tight_layout()
    fig.savefig(out / "trajectory.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "output/week2")
    plot_energy(out_dir)
    plot_trajectory(out_dir)
    print(f"Saved icp_energy.png and trajectory.png to {out_dir}")
