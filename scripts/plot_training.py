#!/usr/bin/env python3
"""Generate a clean vector SVG (or high-DPI PNG) training chart from Aria-stt `metrics.jsonl`.

Usage:
    python scripts/plot_training.py --metrics runs/v2_emformer/metrics.jsonl --out assets/training_curves.svg
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path


def plot_training_curves(metrics_path: Path, out_path: Path, title: str) -> None:
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"No rows found in {metrics_path}")

    passes = [r["epoch"] for r in rows]
    train_loss = [r["train_loss"] for r in rows]
    val_loss = [r["val_loss"] for r in rows]
    val_wer = [r["val_wer"] * 100.0 for r in rows]
    val_stream_wer = [r.get("val_stream_wer", r["val_wer"]) * 100.0 for r in rows]
    val_cer = [r["val_cer"] * 100.0 for r in rows]
    hours = rows[-1].get("elapsed_s", 0.0) / 3600.0
    h_int = int(hours)
    m_int = round((hours - h_int) * 60)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "svg.fonttype": "path",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.85,
            "grid.color": "#e5e7eb",
            "grid.linewidth": 0.75,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=300, facecolor="#ffffff")
    fig.subplots_adjust(left=0.058, right=0.895, top=0.77, bottom=0.145, wspace=0.44)

    xticks = [1, 5, 10, 15, 20, passes[-1]] if passes[-1] >= 20 else passes
    for ax in (ax1, ax2):
        ax.set_facecolor("#ffffff")
        ax.grid(True, axis="y", linestyle="-", alpha=0.85, zorder=0)
        ax.grid(True, axis="x", linestyle=":", alpha=0.55, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors="#475569", labelsize=9.2, length=3.5, width=0.8)
        ax.set_xlabel("Passes over the data", fontsize=9.8, color="#334155", labelpad=7)
        ax.set_xticks(xticks)
        ax.set_xlim(0.7, passes[-1] + 0.45)

    # --- Panel 1: Loss ---
    ax1.plot(
        passes,
        train_loss,
        color="#94a3b8",
        lw=2.1,
        marker="o",
        ms=3.4,
        markerfacecolor="#ffffff",
        markeredgewidth=1.5,
        zorder=3,
    )
    ax1.plot(
        passes,
        val_loss,
        color="#4338ca",
        lw=2.6,
        marker="o",
        ms=3.8,
        markerfacecolor="#4338ca",
        zorder=4,
    )

    x_end = passes[-1] + 0.35
    ax1.text(
        x_end,
        train_loss[-1],
        f"Training  {train_loss[-1]:.2f}",
        va="center",
        ha="left",
        fontsize=9.2,
        fontweight="medium",
        color="#64748b",
    )
    ax1.text(
        x_end,
        val_loss[-1],
        f"Validation  {val_loss[-1]:.2f}",
        va="center",
        ha="left",
        fontsize=9.4,
        fontweight="bold",
        color="#4338ca",
    )

    ax1.set_title("Loss", loc="left", fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax1.set_ylabel("Loss (lower is better)", fontsize=9.5, color="#475569", labelpad=6)
    ax1.set_ylim(0.45, max(train_loss) * 1.05)

    # --- Panel 2: Errors ---
    ax2.fill_between(passes, val_wer, val_stream_wer, color="#f59e0b", alpha=0.13, zorder=2)
    ax2.plot(
        passes,
        val_stream_wer,
        color="#d97706",
        lw=2.3,
        marker="o",
        ms=3.5,
        markerfacecolor="#ffffff",
        markeredgewidth=1.6,
        zorder=4,
    )
    ax2.plot(
        passes,
        val_wer,
        color="#059669",
        lw=2.6,
        marker="o",
        ms=3.8,
        markerfacecolor="#059669",
        zorder=5,
    )
    ax2.plot(
        passes,
        val_cer,
        color="#0284c7",
        lw=1.7,
        ls="--",
        zorder=3,
    )

    ax2.text(
        x_end,
        val_stream_wer[-1] + 1.0,
        f"Live (640 ms)  {val_stream_wer[-1]:.1f}%",
        va="center",
        ha="left",
        fontsize=9.2,
        fontweight="bold",
        color="#b45309",
    )
    ax2.text(
        x_end,
        val_wer[-1] - 1.3,
        f"Files  {val_wer[-1]:.1f}%",
        va="center",
        ha="left",
        fontsize=9.4,
        fontweight="bold",
        color="#047857",
    )
    ax2.text(
        x_end,
        val_cer[-1],
        f"Letters  {val_cer[-1]:.1f}%",
        va="center",
        ha="left",
        fontsize=9.0,
        color="#0369a1",
    )

    ax2.set_title("Errors on unseen clips (no language model)", loc="left", fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
    ax2.set_ylabel("Error rate (%)", fontsize=9.5, color="#475569", labelpad=6)
    ax2.set_ylim(5.0, max(val_stream_wer) * 1.06)

    # Subtle header matching the README's calm editorial voice
    fig.text(0.058, 0.925, title, fontsize=14.0, fontweight="bold", color="#0f172a")
    fig.text(
        0.058,
        0.858,
        f"{len(passes)} passes over 1,143 hours of Italian · {h_int} h {m_int:02d} min on one GPU",
        fontsize=9.8,
        color="#64748b",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict[str, object] = {"facecolor": fig.get_facecolor(), "bbox_inches": "tight", "pad_inches": 0.22}
    if out_path.suffix.lower() != ".svg":
        save_kwargs["dpi"] = 300
    fig.savefig(out_path, **save_kwargs)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Aria-stt training curves from metrics.jsonl.")
    p.add_argument("--metrics", type=Path, default=Path("runs/v2_emformer/metrics.jsonl"))
    p.add_argument("--out", type=Path, default=Path("assets/training_curves.svg"))
    p.add_argument("--title", type=str, default="How Aria-stt learned")
    args = p.parse_args()
    plot_training_curves(args.metrics, args.out, args.title)


if __name__ == "__main__":
    main()
