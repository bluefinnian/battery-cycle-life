"""Project figures, in one shared style.  Run:  python -m battery.plots"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from battery.load import ROOT, load_cells

FIGURES = ROOT / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
# One hue, light to dark: cycle life is a magnitude, not a category.
LIFE_CMAP = LinearSegmentedColormap.from_list(
    "life", ["#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"]
)
LIFE_TICKS = [150, 300, 500, 1000, 2000]


def use_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7,
        "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    })


def life_norm(cells) -> LogNorm:
    life = [c["cycle_life"] for c in cells]
    return LogNorm(min(life), max(life))


def life_colorbar(fig, ax, norm) -> None:
    bar = fig.colorbar(ScalarMappable(norm, LIFE_CMAP), ax=ax, pad=0.02)
    bar.set_label("Cycle life (cycles, log scale)")
    bar.set_ticks(LIFE_TICKS, labels=[f"{t:,}" for t in LIFE_TICKS])
    bar.minorticks_off()
    bar.outline.set_visible(False)


def capacity_fade(cells):
    """Discharge capacity against cycle number, one line per cell."""
    use_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    norm = life_norm(cells)
    for c in sorted(cells, key=lambda c: -c["cycle_life"]):
        cyc, qd = c["summary"]["cycle"], c["summary"]["QD"]
        ok = (qd > 0.5) & (qd < 1.3)  # display only: hides zero and spike readings
        ax.plot(cyc[ok], qd[ok], color=LIFE_CMAP(norm(c["cycle_life"])), lw=0.9, alpha=0.9)
    ax.axhline(0.88, color=MUTED, lw=1.3, ls=(0, (6, 4)), zorder=1)
    ax.text(0.995, 0.877, "End of life: 0.88 Ah (80% of nominal)", color=MUTED, fontsize=9,
            ha="right", va="top", transform=ax.get_yaxis_transform())
    ax.set(xlabel="Cycle number", ylabel="Discharge capacity (Ah)", ylim=(0.86, 1.12),
           title=f"Capacity fade of {len(cells)} LFP/graphite cells")
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    life_colorbar(fig, ax, norm)
    return fig


def save(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


if __name__ == "__main__":
    save(capacity_fade(load_cells()), "capacity_fade")
    print("figures/capacity_fade.png")
