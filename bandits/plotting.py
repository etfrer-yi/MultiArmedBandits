"""
Plotting utilities for bandit benchmarks.

Each series is rendered as:
  - a continuous line through every data point, with a line style that
    matches the agent family
  - scattered marker dots (sampled every `dot_every` steps) in the same
    colour, with a shape that also encodes the agent family

Agent family encodings:

  Family          Marker    Line style    Rationale
  ─────────────   ──────    ──────────    ─────────────────────────────────
  ε-Greedy        ○  (o)    solid  (─)    circle / unbroken
  UCB             △  (^)    dashed (╌)    triangle / segmented
  Gradient        □  (s)    dotted (·)    square / pointwise
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# ── Style registry ────────────────────────────────────────────────────────────

# Keyed on label prefix (must match what main.py uses).
_STYLE_MAP: dict[str, dict] = {
    "ε":    {"marker": "o", "linestyle": "-"},        # solid
    "UCB":  {"marker": "^", "linestyle": "--"},       # dashed
    "Grad": {"marker": "s", "linestyle": ":"},        # dotted
}

_DEFAULT_STYLE: dict = {"marker": "D", "linestyle": "-."}


def _style_for(label: str) -> dict:
    for prefix, style in _STYLE_MAP.items():
        if label.startswith(prefix):
            return style
    return _DEFAULT_STYLE


# ── Main plot function ────────────────────────────────────────────────────────

def plot_avg_reward(
    results: dict[str, dict[str, np.ndarray]],
    title: str = "Multi-Armed Bandit Benchmark",
    save_path: str | None = None,
    dot_every: int = 40,
) -> None:
    """
    Combined plot for all agent families.

    Parameters
    ----------
    results : dict
        Mapping of label → simulation result dict (as returned by
        run_simulation).  Labels should start with "ε", "UCB", or "Gradient"
        so the correct marker shape and line style are chosen automatically.
    title : str
        Overall figure title.
    save_path : str | None
        If provided, save the figure here instead of displaying it.
    dot_every : int
        Plot one marker dot every this many steps (keeps the plot readable
        when n_steps is large).  The continuous line still passes through
        every point.
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)

    # Colour cycle — tab20 for >10 series, tab10 otherwise
    n_series = len(results)
    cmap = plt.colormaps["tab20"] if n_series > 10 else plt.colormaps["tab10"]
    colors = [cmap(i / max(n_series - 1, 1)) for i in range(n_series)]

    for (label, result), color in zip(results.items(), colors):
        style = _style_for(label)
        marker    = style["marker"]
        linestyle = style["linestyle"]

        avg_reward  = result["avg_reward"]
        avg_optimal = result["avg_optimal"] * 100
        steps = np.arange(1, len(avg_reward) + 1)

        # Indices where we drop a marker dot
        dot_idx = np.arange(0, len(steps), dot_every)

        for ax, series in zip(axes, [avg_reward, avg_optimal]):
            # Continuous line through every point (no markers on the line itself)
            ax.plot(
                steps, series,
                color=color,
                linestyle=linestyle,
                linewidth=1.2,
                alpha=0.85,
                zorder=2,
            )
            # Marker dots at regular intervals, drawn on top
            ax.scatter(
                steps[dot_idx],
                series[dot_idx],
                color=color,
                marker=marker,
                s=22,
                linewidths=0.4,
                edgecolors="white",
                zorder=3,
                label=label,
            )

    # ── Axes formatting ───────────────────────────────────────────────────────
    axes[0].set_ylabel("Average Reward", fontsize=10)
    axes[0].grid(alpha=0.25, linestyle="--")

    axes[1].set_ylabel("% Optimal Action", fontsize=10)
    axes[1].set_xlabel("Step", fontsize=10)
    axes[1].set_ylim(0, 100)
    # Data is already in 0–100 range; just append a "%" symbol to ticks.
    axes[1].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{v:.0f}%")
    )
    axes[1].grid(alpha=0.25, linestyle="--")

    # ── Legend ────────────────────────────────────────────────────────────────
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))   # deduplicate
        ax.legend(
            by_label.values(),
            by_label.keys(),
            loc="lower right",
            fontsize=7.5,
            ncols=2,
            framealpha=0.7,
            markerscale=1.4,
        )

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
