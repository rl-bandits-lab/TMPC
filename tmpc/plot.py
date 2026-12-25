"""Figures of the rewards and of the judge outcomes."""

import argparse
import math
import os

from tmpc import io

STYLE = {
    "tmpc": ("TMPC (guideline subgoals)", "#257de0", "o"),
    "bon": ("Best-of-N", "#666666", ""),
    "tmpc_segment": ("TMPC (segment subgoals)", "#00b894", "s"),
    "tpo": ("TPO", "#f47230", "^"),
}
OTHER_COLORS = ("#8e44ad", "#8a6d00")
OUTCOMES = (
    ("wins", "Win", "#257de0", "white"),
    ("ties", "Tie", "#d9d9d9", "#191919"),
    ("losses", "Loss", "#dc3c3d", "white"),
)
LABELS = {
    "helpsteer3": "HelpSteer3",
    "ultrafeedback": "UltraFeedback",
    "alpacaeval": "AlpacaEval",
    "qwen3-4b": "Qwen3-4B",
    "llama-3.2-3b": "Llama-3.2-3B",
}


def label(name):
    return LABELS.get(name, name)


def style(method, others):
    return STYLE.get(method) or (method, OTHER_COLORS[others.index(method) % len(OTHER_COLORS)], "d")


def rank(method):
    return list(STYLE).index(method) if method in STYLE else len(STYLE)


def clean(ax, sides):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in sides)
        ax.spines[side].set_color("#c8c8c8")
    ax.tick_params(length=0, colors="#666666", labelsize=8)


def draw_reward(plt, rows, path):
    datasets, policies = list(dict.fromkeys(r["dataset"] for r in rows)), list(dict.fromkeys(r["policy"] for r in rows))
    methods = {m for r in rows for m in r["curves"]}
    others, handles = sorted(methods - set(STYLE)), {}
    columns = min(len(methods), 4 * len(datasets) // 3)
    legend = 0.15 + 0.2 * math.ceil(len(methods) / columns)
    height = 2.6 * len(policies) + 0.25 + legend
    fig, axes = plt.subplots(
        len(policies), len(datasets), squeeze=False, sharex=True, figsize=(3.4 * len(datasets), height)
    )
    for r in rows:
        ax = axes[policies.index(r["policy"])][datasets.index(r["dataset"])]
        for method in sorted(r["curves"], key=rank, reverse=True):
            name, color, marker = style(method, others)
            points = [p for p in r["curves"][method] if p["n"] >= 5]
            (handles[method],) = ax.plot(
                [p["n"] for p in points],
                [p["score"] for p in points],
                color=color,
                lw=2,
                marker=marker,
                ms=6,
                mec="white",
                mew=1,
                label=name,
            )
        ax.set_title(f"{label(r['dataset'])}, {label(r['policy'])}", fontsize=10, color="#191919")
        ax.grid(axis="y", color="#e8e8e8", lw=0.8)
        ax.set_axisbelow(True)
        clean(ax, ("bottom",))
    fig.supxlabel("Generations per prompt", fontsize=9, color="#191919")
    fig.supylabel("Best reward so far", fontsize=9, color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 1 - legend / height))
    order = sorted(handles, key=rank)
    fig.legend(
        [handles[m] for m in order],
        [handles[m].get_label() for m in order],
        loc="upper center",
        ncol=columns,
        frameon=False,
        fontsize=9,
    )
    fig.savefig(path, dpi=200)


def draw_judge(plt, rows, path):
    rows = [r for r in rows if r.get("judge")]
    fig, ax = plt.subplots(figsize=(7.2, 0.6 * len(rows) + 1.1))
    for y, r in enumerate(rows):
        left, n = 0, sum(r["judge"][key] for key, *_ in OUTCOMES)
        for key, name, color, ink in OUTCOMES:
            share = 100 * r["judge"][key] / n
            ax.barh(
                y, share, left=left, height=0.76, color=color, edgecolor="white", lw=2, label=name if y == 0 else None
            )
            if share >= 6:
                ax.text(
                    left + share / 2,
                    y,
                    f"{share:.1f}%\n({r['judge'][key]})",
                    ha="center",
                    va="center",
                    color=ink,
                    fontsize=8,
                )
            left += share
    ax.set_yticks(range(len(rows)), [f"{label(r['dataset'])}, {label(r['policy'])}" for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    method, against = (style(rows[0]["judge"][k], [rows[0]["judge"][k]])[0] for k in ("method", "against"))
    ax.set_xlabel(
        f"{method} against {against}, {rows[0]['judge']['budget']} generations each", fontsize=9, color="#191919"
    )
    ax.set_xticks(range(0, 101, 20), [f"{x}%" for x in range(0, 101, 20)])
    clean(ax, ())
    ax.tick_params(axis="y", colors="#191919", labelsize=9)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.3 / fig.get_figheight()))
    fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(path, dpi=200)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(prog="python -m tmpc.plot", description="Reward and judge figures of a summary")
    parser.add_argument("summary", help="JSON file written by python -m tmpc summarize")
    parser.add_argument("--out", help="folder of the figures; defaults to the folder of the summary")
    args = parser.parse_args()
    rows = io.read_json(args.summary)
    folder, name = os.path.split(os.path.splitext(args.summary)[0])
    base = os.path.join(args.out or folder, name)
    draw_reward(plt, rows, f"{base}-reward.png")
    if any(r.get("judge") for r in rows):
        draw_judge(plt, rows, f"{base}-judge.png")


if __name__ == "__main__":
    main()
