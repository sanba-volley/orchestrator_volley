#!/usr/bin/env python3
"""Plot GPU utilization over time from a *_perf_gpu.csv produced by the Rust run.

Usage:
    python plot_gpu.py                 # usa il CSV piu' recente in output/
    python plot_gpu.py path/to.csv     # usa un file specifico

Output: salva un PNG accanto al CSV (gpu_util.png) e apre il grafico.
Richiede: pip install pandas matplotlib
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

# ── Opzioni ──────────────────────────────────────────────────────────
SHOW_PLAY_NO_PLAY = True   # False per nascondere il pannello play/no-play
FPS = 25.0                 # frame al secondo dei video (per il pannello)
# ─────────────────────────────────────────────────────────────────────

COLORS = ["#c7e9c0", "#bdd7e7", "#fdd0a2", "#fbb4ae", "#d9d9d9", "#ccc1e6"]


def find_latest_csv() -> Path:
    candidates = sorted(Path("output").glob("*/*_perf_gpu.csv"))
    if not candidates:
        sys.exit("Nessun file *_perf_gpu.csv trovato in output/. Passa il percorso come argomento.")
    return candidates[-1]


def find_gamestate(csv_path: Path) -> Path | None:
    prefix = csv_path.name.split("_perf_gpu.csv")[0]
    candidates = sorted(csv_path.parent.glob(f"{prefix}*_gamestate.json"))
    if candidates:
        return candidates[0]
    candidates = sorted(csv_path.parent.glob("*_gamestate.json"))
    return candidates[0] if candidates else None


def load_segments(gamestate_path: Path) -> list[tuple[str, int, int]]:
    data = json.loads(gamestate_path.read_text(encoding="utf-8"))
    return [(s["label"], s["start_frame"], s["end_frame"]) for s in data["segments"]]


def draw_play_strip(ax, segments: list[tuple[str, int, int]]) -> None:
    for label, start, end in segments:
        color = "#2ca02c" if label == "play" else "#d62728"
        ax.axvspan(start / FPS, end / FPS, color=color, alpha=0.7)
    ax.set_xlabel("Tempo video (s)")
    ax.set_yticks([])
    ax.set_ylim(0, 1)
    ax.set_title("Play / no-play (maschera gamestate)")
    handles = [
        Patch(facecolor="#2ca02c", alpha=0.7, label="play"),
        Patch(facecolor="#d62728", alpha=0.7, label="no-play"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=9, ncol=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot GPU utilization over time")
    parser.add_argument(
        "csv",
        nargs="?",
        type=Path,
        default=None,
        help="percorso al file *_perf_gpu.csv (default: il piu' recente in output/)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="salva il PNG senza aprire la finestra del grafico",
    )
    args = parser.parse_args()

    csv_path = args.csv or find_latest_csv()
    print(f"Leggo: {csv_path}")

    df = pd.read_csv(csv_path)
    df = df[df["gpu_util_pct"] >= 0]
    if df.empty:
        sys.exit("Nessun campione GPU valido (gpu_util_pct >= 0).")

    x = df["t_ms"].values / 1000.0
    secs = df["section"].values

    gamestate_path = find_gamestate(csv_path) if SHOW_PLAY_NO_PLAY else None

    if gamestate_path is not None:
        fig, (ax_strip, ax) = plt.subplots(
            2, 1, figsize=(12, 7), height_ratios=[1, 3], sharex=False
        )
        segments = load_segments(gamestate_path)
        draw_play_strip(ax_strip, segments)
        print(f"Pannello play/no-play da: {gamestate_path}")
    else:
        fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(x, df["gpu_util_pct"].values, color="#1f77b4", lw=1.2)

    # Sfondo colorato per sezione (zone contigue, come appaiono nel tempo).
    spans: list[tuple[str, float, float]] = []
    cur_start = x[0]
    cur_sec = secs[0]
    for i in range(1, len(x)):
        if secs[i] != cur_sec:
            spans.append((cur_sec, cur_start, x[i]))
            cur_start = x[i]
            cur_sec = secs[i]
    spans.append((cur_sec, cur_start, x[-1]))

    seen: dict[str, str] = {}
    for name, s, e in spans:
        color = COLORS[len(seen) % len(COLORS)]
        seen.setdefault(name, color)
        ax.axvspan(s, e, color=seen[name], alpha=0.45)

    handles = [Patch(facecolor=c, alpha=0.45, label=n) for n, c in seen.items()]
    ax.legend(handles=handles, loc="upper right", fontsize=9)

    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Utilizzo GPU (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 10))
    ax.grid(alpha=0.3)
    ax.set_title(f"Utilizzo GPU durante la run ({csv_path.parent.name})")

    out_png = csv_path.with_name("gpu_util.png")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    print(f"Salvato: {out_png}")

    summary = (
        df.groupby("section")["gpu_util_pct"]
        .agg(media="mean", max="max", campioni="count")
        .round(1)
    )
    print("\nRiepilogo per sezione:")
    print(summary.to_string())

    try:
        if not args.no_show:
            plt.show()
    except Exception:
        pass  # ambiente senza GUI: il PNG e' gia' stato salvato


if __name__ == "__main__":
    main()