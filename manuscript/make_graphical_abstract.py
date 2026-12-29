#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""The graphical abstract: one axis, two consequences, one benchmark on the wrong side.

Design
------
The paper's argument is a single arc, and the arc is easier to see than to read:

    escape maps are ratios  ->  the numerator-denominator R^2 decides what the
    division costs  ->  and the community's benchmark dataset sits on the wrong
    side of the line

So this is **two stacked panels sharing one x axis**, not three boxes in a row.
Sharing the axis is the point: the same quantity drives both consequences, and a
reader sees that without being told. Above them, one line of text says what the
measurement is; below them, one line of code says what to do about it.

Colour follows the two sides of the crossing, which are real entities in the
argument -- the division adds variance on one side of it and removes variance on
the other -- so the two sides are blue and red with the crossing drawn between
them, and every region is directly labelled rather than relying on colour alone.
The labels say what the panel measures: how much of the numerator the division
removes.  An earlier draft labelled the low side "the ratio is worth having",
which the analysis does not support -- the small advantage the ratio shows there
depends on the treatment of zero counts -- and implied that what the high side
removes is signal, which the panel cannot see.

Everything numeric is read from the stored analysis outputs.  Nothing is
typed. The AAV2 A20 marker is computed from
``results/escape_ratio_artifact.json`` (its R^2 and its ratio-to-numerator
agreement) rather than transcribed from figure 2, so it cannot drift away from
the numbers the text quotes.

The palette is the one `make_figures.py` already uses, and the blue/red pair was
checked against the dataviz validator: CVD separation Delta E 25.5 (deutan) /
30.7 (tritan), normal-vision Delta E 29.8, both above the 3:1 contrast floor.

Output: figures/graphical_abstract.png and .pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
LIT = HERE.parent / "analysis" / "results"
FIGS = HERE / "figures"
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

BLUE, ORANGE, GREEN, YELLOW, RED = "#2A78D6", "#EB6834", "#1BAF7A", "#EDA100", "#B03A2E"
GREY = "#8A8A85"
INK = "#1A1A1A"

#: The regime shading.  Light enough that points sit on top of it.
TINT_BLUE = "#E8F0FB"
TINT_RED = "#F7E9E6"

#: The bottom panel's y range.  Unlike the kept-value version this does not need
#: clipping -- a difference of two correlations is bounded by construction.
DELTA_FLOOR, DELTA_CEIL = -0.72, 0.62


def sweep() -> tuple:
    """Per-condition (R^2, variance removed) across every dataset with a curve."""
    records = json.loads((LIT / "dms_sweep.json").read_text(encoding="utf-8"))
    points = [point for record in records if record.get("curve")
              for point in record["curve"]]
    return (np.array([p["r2"] for p in points]),
            np.array([p["var_removed_pct"] for p in points]))


def replicates() -> tuple:
    """Per-condition change in cross-library agreement, against R^2.

    The change the division makes -- ratio rho minus numerator rho -- rather
    than the ratio of the two: it is a difference of correlations, so it stays
    finite when the numerator's agreement is small, and it is the statistic the
    manuscript's inference rests on.
    """
    rows = [r for r in json.loads((LIT / "replicate_multi.json").read_text(encoding="utf-8"))
            if r.get("kept") is not None]
    return (np.array([r["r2"] for r in rows]),
            np.array([r["rho_ratio"] - r["rho_numerator"] for r in rows]),
            len({r["dataset"] for r in rows}))


def aav2_endpoint() -> tuple:
    """The AAV2 A20 marker, derived rather than transcribed.

    Its x is the endpoint's own numerator-denominator R^2; its y is the change
    the division makes to the endpoint's own replicate correlation.  Both come
    from the artifact, so if that analysis is re-run the marker moves with it.
    """
    a = json.loads((LIT / "escape_ratio_artifact.json").read_text(encoding="utf-8"))
    return (a["shared_variance"],
            a["replicate_spearman_escape"] - a["replicate_spearman_antibody"])


def bare(axes) -> None:
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)


def main() -> int:
    r2_sweep, removed = sweep()
    r2_rep, kept, n_datasets = replicates()
    star_x, star_y = aav2_endpoint()

    # where the division changes sign -- computed, as in figure 1
    slope, intercept, _, _, _ = stats.linregress(r2_sweep, removed)
    crossing = -intercept / slope
    if not 0 < crossing < 1:
        raise SystemExit(f"FATAL: the division changes sign at R^2 = {crossing:.3f}, "
                         f"outside (0, 1); the shading would be meaningless")

    figure = plt.figure(figsize=(7.2, 5.5))
    grid = figure.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.16,
                               left=0.09, right=0.985, top=0.775, bottom=0.175)
    top = figure.add_subplot(grid[0])
    bottom = figure.add_subplot(grid[1], sharex=top)

    # ---- the shared regime background -----------------------------------
    for axes in (top, bottom):
        axes.axvspan(-0.06, crossing, color=TINT_BLUE, zorder=0, lw=0)
        axes.axvspan(crossing, 1.06, color=TINT_RED, zorder=0, lw=0)
        axes.axvline(crossing, color=GREY, lw=1.0, ls=(0, (4, 3)), zorder=2)

    # ---- top: what the division does to the measurement -----------------
    below, above = r2_sweep < crossing, r2_sweep >= crossing
    top.scatter(r2_sweep[below], removed[below], s=17, color=BLUE, alpha=0.6,
                edgecolor="none", zorder=3)
    top.scatter(r2_sweep[above], removed[above], s=17, color=RED, alpha=0.6,
                edgecolor="none", zorder=3)
    span = np.linspace(r2_sweep.min(), r2_sweep.max(), 50)
    top.plot(span, intercept + slope * span, "--", color=INK, lw=1.1, alpha=0.75,
             zorder=4)
    top.axhline(0, color=GREY, lw=0.8, zorder=1)
    # The y axis takes the data's real range.  An earlier draft clipped it at
    # -70 %, which silently hid two influenza conditions at -300 % and -271 %
    # -- the extreme of the very effect the panel is about.
    pad = 0.06 * (removed.max() - removed.min())
    top.set_ylim(removed.min() - pad, removed.max() + pad)
    top.set_ylabel("Variance removed\nby the division (%)")

    top.annotate(f"changes sign at $R^2$ ≈ {crossing:.2f}\n(default zero-count rule)",
                 xy=(crossing, 0), xytext=(crossing + 0.045, -0.40 * abs(removed.min())),
                 fontsize=7.5, color=INK, va="center", ha="left",
                 arrowprops=dict(arrowstyle="->", color=GREY, lw=0.8,
                                 shrinkA=2, shrinkB=3))

    # ---- bottom: what it costs ------------------------------------------
    below_r, above_r = r2_rep < crossing, r2_rep >= crossing
    bottom.scatter(r2_rep[below_r], kept[below_r], s=17,
                   color=BLUE, alpha=0.65, edgecolor="none", zorder=3)
    bottom.scatter(r2_rep[above_r], kept[above_r], s=17,
                   color=RED, alpha=0.65, edgecolor="none", zorder=3)
    bottom.scatter([star_x], [star_y], s=150, marker="*", color=RED, zorder=6,
                   edgecolor="white", linewidth=0.7)
    bottom.axhline(0, color=GREY, lw=0.9, ls=":", zorder=1)
    bottom.set_ylim(DELTA_FLOOR, DELTA_CEIL)
    bottom.set_ylabel("Change in agreement\n(ratio $\\rho$ − numerator $\\rho$)")
    bottom.set_xlabel("Numerator–denominator $R^2$")

    rho = stats.spearmanr(r2_rep, kept)
    # The band below the lowest point is empty across the right of the panel,
    # so the label goes there and the leader does not cross the cloud.
    bottom.annotate("AAV2 A20 — the community benchmark for capsid escape",
                    xy=(star_x + 0.015, star_y + 0.015), xytext=(0.995, -0.635),
                    fontsize=7.5, color=INK, ha="right", va="center",
                    arrowprops=dict(arrowstyle="->", color=GREY, lw=0.8,
                                    shrinkA=3, shrinkB=4,
                                    connectionstyle="arc3,rad=0.18"))

    for axes in (top, bottom):
        bare(axes)
        axes.set_xlim(-0.05, 1.03)

    # regime labels sit on the top panel, where there is room; the two lower
    # labels the first draft carried here were dropped -- the headers already
    # say the same thing, and three labels in one corner is clutter.
    # Both labels state what the panel measures.  "the ratio is worth having"
    # was the first draft's wording for the left side and is stronger than the
    # data support (that advantage depends on the zero-count rule), and
    # "removes signal" was its wording for the right, which the panel cannot see.
    # Both sit on one baseline near the bottom of the panel: that band is empty
    # on both sides, whereas at the top the right label ran through the fit line
    # and the points that follow it, and at mid height through the red cloud.
    baseline = -0.62 * abs(removed.min())
    top.text(crossing - 0.028, baseline, "the division adds variance",
             fontsize=8.5, color=BLUE, ha="right", va="center", fontweight="bold")
    top.text(crossing + 0.028, baseline, "the division removes most of the numerator",
             fontsize=8.5, color=RED, ha="left", va="center", fontweight="bold")

    # ---- the header and the footer --------------------------------------
    figure.text(0.09, 0.965,
                "Every antibody-escape map is a ratio.",
                fontsize=15, color=INK, fontweight="bold", va="top")
    figure.text(0.09, 0.905,
                "Its numerator and its denominator share variance to a degree that "
                "varies by three orders of magnitude —",
                fontsize=9.5, color=INK, va="top")
    figure.text(0.09, 0.867,
                "and that one number says how much of the numerator the division removes — "
                "not whether what it removed was noise.",
                fontsize=9.5, color=INK, va="top")

    figure.text(0.09, 0.078,
                "Report it:   rho2 = np.square(np.corrcoef(np.log(a), np.log(p))[0, 1])",
                fontsize=8.5, color=INK, va="center", family="monospace")
    # "datasets", as the text says.  The 22 are repository panels, and several
    # of them are different antibodies assayed on the same two libraries, so
    # they are not 22 library pairs and must not be called that here.
    mantissa, exponent = f"{rho.pvalue:.0e}".split("e")
    figure.text(0.09, 0.030,
                f"Across {len(r2_rep)} conditions in {n_datasets} datasets, "
                f"the division's cost grows as $R^2$ rises  "
                f"($\\rho$ = {f'{rho.statistic:+.3f}'.replace('-', '−')}, "
                f"$p$ = {mantissa} × 10$^{{{int(exponent)}}}$).",
                fontsize=7.5, color=GREY, va="center")

    for suffix in ("png", "pdf"):
        figure.savefig(FIGS / f"graphical_abstract.{suffix}", bbox_inches="tight")
    plt.close(figure)

    # Printed relative to the repository, so a run's log does not embed whoever
    # ran it -- which matters here because the notebook saves this output.
    root = HERE.parent.parent
    for suffix in ("png", "pdf"):
        path = FIGS / f"graphical_abstract.{suffix}"
        print(f"wrote {path.relative_to(root)}")
    print(f"  crossing at R^2 = {crossing:.3f}")
    print(f"  AAV2 A20 at ({star_x:.3f}, {star_y:.3f})")
    print(f"  top panel  n = {len(r2_sweep)}")
    print(f"  bottom     n = {len(r2_rep)} conditions, {n_datasets} datasets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
