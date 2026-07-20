#!/usr/bin/env python3
"""Horizontal bar chart of inference throughput across compute paths.

Reads results/bench_log.csv (the latest row per label) and renders
images/latency.png. Fixed category order, direct value labels, one hue per
backend family (blue=CPU, green=NPU), no legend needed since every bar is labeled.
"""
import csv
import matplotlib.pyplot as plt

CSV_PATH = "../results/bench_log.csv"
OUT_PATH = "../images/latency.png"

# label -> (display name, color, note)
COLORS = {
    "cpu": "#2a78d6",
    "npu": "#1baf7a",
}

# fixed display order, top to bottom (matplotlib draws bottom-up, so reverse it)
ORDER = [
    "cpu_float32_1thread",
    "cpu_float32_8thread",
    "htp_default",
    "cpu_w8a8_8thread",
    "htp_w8a8",
]
DISPLAY = {
    "cpu_float32_1thread": ("CPU float, 1 thread (default)", "cpu"),
    "cpu_float32_8thread": ("CPU float, 8 threads", "cpu"),
    "htp_default": ("NPU float (Hexagon HTP)", "npu"),
    "cpu_w8a8_8thread": ("CPU w8a8, 8 threads", "cpu"),
    "htp_w8a8": ("NPU w8a8 (Hexagon HTP)", "npu"),
}


def latest_rows(csv_path):
    rows = {}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            rows[row["label"]] = row  # later rows overwrite earlier ones
    return rows


def main():
    rows = latest_rows(CSV_PATH)
    labels, fps_vals, colors, text_labels = [], [], [], []
    for key in ORDER:
        if key not in rows:
            continue
        name, color_key = DISPLAY[key]
        fps = float(rows[key]["fps"])
        labels.append(name)
        fps_vals.append(fps)
        colors.append(COLORS[color_key])
        text_labels.append(f"{fps:.1f} FPS")

    # reverse so the first entry in ORDER appears at the top of the chart
    labels, fps_vals, colors, text_labels = (
        labels[::-1], fps_vals[::-1], colors[::-1], text_labels[::-1]
    )

    fig, ax = plt.subplots(figsize=(8, 0.7 * len(labels) + 1.2))
    bars = ax.barh(labels, fps_vals, color=colors, height=0.55)

    for bar, text in zip(bars, text_labels):
        ax.text(bar.get_width() + max(fps_vals) * 0.015, bar.get_y() + bar.get_height() / 2,
                text, va="center", ha="left", fontsize=11, color="#1a1a1a")

    ax.set_xlabel("Inference throughput (FPS, higher is better)", fontsize=11)
    ax.set_title("YOLOv11n on the IQ-9075 EVK: CPU vs NPU", fontsize=13, pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#888888")
    ax.tick_params(colors="#333333", labelsize=11)
    ax.set_xlim(0, max(fps_vals) * 1.18)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=150)
    print(f"saved {OUT_PATH}")


if __name__ == "__main__":
    main()
