"""Project figures, in one shared style.  Run:  python -m battery.plots"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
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


def dqdv_change(cells):
    """dQ/dV at cycles 10 and 100 for typical short- and long-lived cells, and the peak shift."""
    from battery.electrochemistry import changes, dqdv

    use_style()
    ranked = sorted(cells, key=lambda c: c["cycle_life"])
    picks = [("Short-lived", ranked[len(ranked) // 20]), ("Long-lived", ranked[-(len(ranked) // 20) - 1])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), gridspec_kw={"wspace": 0.28, "width_ratios": [1, 1, 1.15]})
    for ax, (label, c) in zip(axes, picks):
        for cycle, color, style in ((10, "#9dc8f7", "-"), (100, "#0e3d7e", "-")):
            ax.plot(VOLTAGE, dqdv(c, cycle), color=color, ls=style, lw=2, label=f"Cycle {cycle}")
        ax.set(xlim=(2.7, 3.35), ylim=(0, 7.6), xlabel="Voltage (V)", ylabel="-dQ/dV (Ah/V)",
               title=f"{label}: {c['cycle_life']:,.0f} cycles")
        ax.legend(loc="upper left", fontsize=9)
    axes[1].set_ylabel("")
    ax = axes[2]
    ax.scatter([c["cycle_life"] for c in cells], [changes(c)["peak_shift_mv"] for c in cells],
               s=36, color="#257de0", edgecolor="white", linewidth=0.8)
    ax.set(xscale="log", xlabel="Cycle life (cycles, log scale)", ylabel="Peak shift, cycle 10 to 100 (mV)",
           title="All 124 cells")
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(LIFE_TICKS))
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    return fig


def unseen_batch(first, fixed, summaries):
    """The one-shot test on the 2019 batch, and the same frozen model after the clock fix."""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True, gridspec_kw={"wspace": 0.06})
    lim = (350, 3900)
    for ax, d, s, title in zip(axes, (first, fixed), summaries,
                               ("One-time test", "After fixing the clock bug (post-hoc)")):
        d = d[d["split"] == "unseen"]
        s = s.loc["unseen"]
        ax.plot(lim, lim, color=MUTED, lw=1.3, ls=(0, (6, 4)), zorder=1)
        ax.vlines(d["cycle_life"], d["low"], d["high"], color="#b6d5f8", lw=2, zorder=2,
                  label="90% prediction interval")
        for flag, color, marker, label in ((False, "#0e3d7e", "o", "Not flagged"),
                                           (True, "#f47230", "D", "Flagged as unlike training")):
            m = d["flagged"] == flag
            if m.any():
                ax.scatter(d.loc[m, "cycle_life"], d.loc[m, "predicted"], s=40, color=color, marker=marker,
                           edgecolor="white", linewidth=0.8, zorder=3, label=f"{label} ({m.sum()})")
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="Observed cycle life (cycles)",
               title=f"{title}\n{s['error']:.1f}% error, {s['covered']:.0f} of {s['cells']:.0f} in range")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(matplotlib.ticker.FixedLocator([500, 1000, 2000]))
            axis.set_major_formatter(lambda x, _: f"{x:,.0f}")
            axis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.legend(loc="lower right", fontsize=9)
    axes[0].set_ylabel("Predicted cycle life (cycles)")
    return fig


def formation_fit(d):
    """Held-out predictions for recipes the formation model never saw."""
    use_style()
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    lim = (420, 1450)
    ax.plot(lim, lim, color=MUTED, lw=1.3, ls=(0, (6, 4)), zorder=1)
    ax.scatter(d["cycle_life"], d["predicted"], s=40, color="#257de0", edgecolor="white", linewidth=0.8, zorder=3)
    error = ((d["predicted"] - d["cycle_life"]).abs() / d["cycle_life"]).mean() * 100
    ax.set(xlim=lim, ylim=lim, aspect="equal", xlabel="Measured cycle life (cycles)",
           ylabel="Predicted cycle life (cycles)",
           title=f"Cycle life from formation settings\n{len(d)} cells, {error:.1f}% error on unseen recipes")
    return fig


def design_effects(effects):
    """Simulated fade when each design input moves across its range, others at the reference."""
    from battery.design import CYCLES
    from battery.tool import DESIGN_LABELS, FADE

    use_style()
    effects = effects[effects["input"] != "temp_c"]  # the tool takes the effect of temperature from measured cells
    wide = effects.pivot(index="input", columns="end", values=[FADE, "value"])
    size = np.log(wide[FADE]).abs().max(axis=1)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.axvline(1, color=MUTED, lw=1.3, zorder=1)
    order = size.sort_values().index
    for y, k in enumerate(order):
        low, high = wide.loc[k, (FADE, "low")], wide.loc[k, (FADE, "high")]
        ax.plot([low, high], [y, y], color="#b6d5f8", lw=5, solid_capstyle="round", zorder=2)
        ax.scatter([low], [y], s=64, color="#9dc8f7", edgecolor="white", zorder=3, label="Lowest value" if y == 0 else None)
        ax.scatter([high], [y], s=64, color="#0e3d7e", edgecolor="white", zorder=3, label="Highest value" if y == 0 else None)
    names = []
    for k in order:
        label, unit = DESIGN_LABELS[k]
        names.append(f"{label}\n{wide.loc[k, ('value', 'low')]:g} to {wide.loc[k, ('value', 'high')]:g} {unit}".strip())
    ax.set_yticks(range(len(order)), names, fontsize=9)
    ax.set(xscale="log", xlabel=f"Capacity lost after {CYCLES} cycles, relative to the reference cell (log scale)",
           title=f"Simulated effect of electrode design on aging ({len(effects)} simulations)")
    ax.set_xticks([0.7, 1, 1.5, 2, 3], minor=False)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}x")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=9, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    return fig


def simulator_check():
    """Measured capacity loss against the simulator, on the tuning cells and on the blind drive-cycle test."""
    from battery import calibrate as c

    use_style()
    guess = pd.read_csv(c.PREDICTIONS, dtype={"experiment": str}).query("experiment == '4'")
    tests = [("Tuned on these cells\n(standard cycling)", c.measured("5"), c.MARKS, pd.read_csv(c.FIT)),
             ("Blind test\n(drive cycle)", c.measured("4"), c.BLIND["4"][1], guess)]
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 5.6), sharex=True, sharey=True)
    for i, (title, real, marks, sim) in enumerate(tests):
        for ax, t in zip(axes[i], c.TEMPS):
            r = real[(real["set_c"] == t) & (real["block"] * 78 <= max(marks))]
            for _, g in r.groupby("cell"):
                ax.plot(g["block"] * 78, g["capacity"], color=INK, lw=1, alpha=0.75, marker="o", ms=2.5, label="Measured, one line per cell")
            for name, color, style in (("tuned", "#2370cd", "-"), ("published", MUTED, (0, (4, 3)))):
                g = sim[(sim["set_c"] == t) & (sim["settings"] == name)]
                ax.plot([0, *g["cycles"]], [0, *g["capacity"]], color=color, lw=2, ls=style, label=f"Simulated, {name} settings")
            if i == 0:
                ax.set_title(f"{t} °C", fontsize=11)
        axes[i, 0].set_ylabel(f"{title}\nCapacity lost (%)")
    for ax in axes[1]:
        ax.set_xlabel("Full cycles")
    axes[0, 0].set(xlim=(0, 1200), ylim=(0, None))
    handles = dict(zip(*axes[0, 0].get_legend_handles_labels()[::-1]))
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("The tuned simulator still missed the blind test", x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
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
        "dqdv": dqdv_change(load_cells()),
        "unseen": unseen_batch(*(pd.read_csv(results / f"{n}_predictions.csv", index_col=0) for n in ("unseen", "unseen_fixed")),
                               [pd.read_csv(results / f"{n}_summary.csv", index_col=0) for n in ("unseen", "unseen_fixed")]),
        "formation": formation_fit(pd.read_csv(results / "formation_predictions.csv", index_col=0)),
        "design_effects": design_effects(pd.read_csv(results / "design_effects.csv")),
        "simulator_check": simulator_check(),
    }
    for name, fig in figures.items():
        save(fig, name)
    return list(figures)


if __name__ == "__main__":
    print("figures:", ", ".join(draw_all()))
