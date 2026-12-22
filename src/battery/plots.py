"""Project figures, in one shared style.  Run:  python -m battery.plots"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from battery.load import ROOT, VOLTAGE, load_cells, row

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


def delta_q_curves(cells):
    """deltaQ_100-10(V), the change in the discharge curve, one line per cell."""
    use_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    norm = life_norm(cells)
    for c in sorted(cells, key=lambda c: -c["cycle_life"]):
        dq = c["Qdlin"][row(100)] - c["Qdlin"][row(10)]
        ax.plot(VOLTAGE, dq, color=LIFE_CMAP(norm(c["cycle_life"])), lw=0.9, alpha=0.9)
    ax.set(xlabel="Voltage (V)", ylabel=r"$\Delta Q_{100-10}$ (Ah)", xlim=(2.0, 3.5),
           title="Change in discharge curve, cycle 10 to cycle 100")
    life_colorbar(fig, ax, norm)
    return fig


SPLITS = {  # one color and one marker per split, in every figure
    "train": ("Train", "#257de0", "o"),
    "primary": ("Primary test", "#f47230", "s"),
    "secondary": ("Secondary test", "#00b894", "^"),
}


def predicted_vs_actual(predictions, model: str = "Full"):
    """Predicted against observed cycle life on log axes, one mark per cell."""
    use_style()
    fig, ax = plt.subplots(figsize=(6, 5.6))
    lim = (120, 2800)
    ax.plot(lim, lim, color=MUTED, lw=1.3, ls=(0, (6, 4)), zorder=1)
    ax.text(178, 163, "Perfect prediction", color=MUTED, fontsize=9, rotation=45,
            rotation_mode="anchor", va="top")
    for key, (label, color, marker) in SPLITS.items():
        d = predictions[predictions["split"] == key]
        err = (d[model] - d["cycle_life"]).abs().div(d["cycle_life"]).mean() * 100
        ax.scatter(d["cycle_life"], d[model], s=46, color=color, marker=marker, edgecolor="white",
                   linewidth=0.9, label=f"{label} ({len(d)} cells, {err:.1f}% error)", zorder=3)
    odd = predictions.loc["b2c1"]
    ax.annotate("b2c1, the paper's\nanomalous cell", (odd["cycle_life"], odd[model]),
                xytext=(-5, 10), textcoords="offset points", fontsize=9, color=MUTED, ha="left")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, aspect="equal",
           xlabel="Observed cycle life (cycles)", ylabel="Predicted cycle life (cycles)",
           title=f"{model} model: cycle life from the first 100 cycles")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator([150, 300, 500, 1000, 2000]))
        axis.set_major_formatter(lambda x, _: f"{x:,.0f}")
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.legend(loc="lower right", fontsize=9, handletextpad=0.3)
    return fig


def coverage(intervals, summary):
    """90% prediction interval for every test cell, sorted by predicted life."""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, key, row in zip(axes, ("primary", "secondary"), summary.itertuples()):
        d = intervals[intervals["split"] == key].sort_values("predicted").reset_index(drop=True)
        ax.vlines(d.index, d["low"], d["high"], color="#b6d5f8", lw=4, label="90% prediction interval")
        for hit, color, marker, label in ((True, "#0e3d7e", "o", "Observed, inside"),
                                          (False, "#f47230", "D", "Observed, outside")):
            m = d["covered"] == hit
            ax.scatter(d.index[m], d.loc[m, "cycle_life"], s=30, color=color, marker=marker,
                       edgecolor="white", linewidth=0.7, zorder=3, label=label)
        ax.set_title(f"{row.Split}: {row.covered} of {row.n} covered ({row.coverage:.1f}%)")
        ax.set(yscale="log", xlabel="Test cells, sorted by predicted life", xticks=[])
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([150, 300, 500, 1000, 2000]))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[0].set_ylabel("Cycle life (cycles)")
    axes[1].legend(loc="lower right", fontsize=9)
    return fig


def earliness_curve(curve):
    """Test error against the number of early cycles the model sees."""
    use_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    curve = curve[curve["rule"] == "scaled base"]
    for key, dodge in (("primary", -0.7), ("secondary", 0.7)):
        label, color, marker = SPLITS[key]
        d = curve[curve["Split"] == label]
        ax.errorbar(d["cycles"] + dodge, d["error"], yerr=[d["error"] - d["lo"], d["hi"] - d["error"]],
                    color=color, marker=marker, ms=7, mec="white", mew=0.9, lw=2, elinewidth=1.2,
                    capsize=3, label=f"{label} (95% CI)")
    ax.axhline(12, color=MUTED, lw=1.3, ls=(0, (6, 4)), zorder=1)
    ax.text(8, 11.6, "Good enough: 12%", color=MUTED, fontsize=9, va="top")
    ax.set(xlabel="Early cycles used", ylabel="Mean percent error (%)", ylim=(0, 32), xlim=(6, 104),
           xticks=[10, 20, 30, 50, 75, 100], title="Test error against cycles of data used")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=9)
    return fig


def save(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def draw_all() -> list[str]:
    """Draw every figure from saved results and the processed cells."""
    results = ROOT / "results"
    figures = {
        "capacity_fade": capacity_fade(load_cells()),
        "delta_q": delta_q_curves(load_cells()),
        "predicted_vs_actual": predicted_vs_actual(pd.read_csv(results / "predictions.csv", index_col=0)),
        "coverage": coverage(pd.read_csv(results / "conformal_intervals.csv", index_col=0),
                             pd.read_csv(results / "conformal_coverage.csv")),
        "earliness": earliness_curve(pd.read_csv(results / "earliness.csv")),
    }
    for name, fig in figures.items():
        save(fig, name)
    return list(figures)


if __name__ == "__main__":
    print("figures:", ", ".join(draw_all()))
