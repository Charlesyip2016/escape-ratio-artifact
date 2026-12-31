"""Publication figures for the ratio-diagnostic paper.

Everything is drawn from the saved analyses under analysis/results/ --
dms_sweep.json (the concentration sweep), replicate_multi.json (the replicate
test), zero_count_sensitivity.json, published_column.json and
escape_ratio_artifact.json -- so a figure cannot disagree with a number in the
text.

    python manuscript/make_figures.py

Writes manuscript/figures/figure1.png ... figure3.png and figureS1.png ...
figureS3.png.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

HERE = Path(__file__).resolve().parent
LIT = HERE.parent / "analysis" / "results"
FIGS = HERE / "figures"
FIGS.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "figure.dpi": 300,
    "pdf.fonttype": 42,     # embed TrueType rather than Type 3 in the vector PDFs
})

BLUE, ORANGE, GREEN, YELLOW, RED = "#2A78D6", "#EB6834", "#1BAF7A", "#EDA100", "#B03A2E"
GREY = "#8A8A85"
INK = "#1A1A1A"


def sweep_points() -> list:
    records = json.loads((LIT / "dms_sweep.json").read_text(encoding="utf-8"))
    return [dict(point, dataset=record["label"])
            for record in records if record.get("curve")
            for point in record["curve"]]


def replicate_points() -> list:
    return json.loads((LIT / "replicate_multi.json").read_text(encoding="utf-8"))


def full_dataset_labels() -> dict:
    """The replicate test's cut dataset label -> the full name.

    ``03_replicate_test.py`` stores each label cut at 30 characters
    ("SARS-CoV-2 XBB.1.5 spike infan"); the full name is the repository name
    with its separators turned into spaces, which the finder's inventory holds.
    A label that was never cut maps to itself.
    """
    hits = json.loads((LIT / "multilibrary_scan.json").read_text(encoding="utf-8"))
    mapping = {}
    for hit in hits:
        repo = hit["repo"] if "/" in hit["repo"] else f"dms-vep/{hit['repo']}"
        name = repo.replace("dms-vep/", "").replace("_DMS", "").replace("_", " ")
        mapping[name[:30]] = name
    return mapping


def signed(value: float, places: int = 3) -> str:
    """A signed number with the typographic minus the text uses."""
    return f"{value:+.{places}f}".replace("-", "−")


def p_value(value: float) -> str:
    """A p-value the way the text prints it -- 6 × 10⁻¹⁴, not 6e-14."""
    mantissa, exponent = f"{value:.0e}".split("e")
    return f"{mantissa} × 10$^{{{int(exponent)}}}$"


def bare(axes) -> None:
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)


def panel_label(axes, letter: str) -> None:
    axes.text(-0.16, 1.06, letter, transform=axes.transAxes,
              fontsize=11, fontweight="bold", va="top", ha="left")


def save(figure, name: str) -> None:
    """PNG for the manuscript build; vector PDF (TrueType-embedded) for submission."""
    figure.savefig(FIGS / f"{name}.png", bbox_inches="tight")
    figure.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")


# --------------------------------------------------------------- figure 1
def figure1() -> None:
    """The diagnostic, and what the division does to the measurement."""
    points = sweep_points()
    counts = np.array([point["median_antibody_count"] for point in points], float)
    r2 = np.array([point["r2"] for point in points])
    removed = np.array([point["var_removed_pct"] for point in points])

    figure, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.1))

    edges = [0, 1, 1.5, 2, 2.5, 4]
    centers, medians, lows, highs = [], [], [], []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (np.log10(counts) >= low) & (np.log10(counts) < high)
        if mask.sum() < 2:
            continue
        centers.append(10 ** ((low + high) / 2))
        medians.append(np.median(r2[mask]))
        lows.append(np.percentile(r2[mask], 25))
        highs.append(np.percentile(r2[mask], 75))
    left.errorbar(centers, medians, yerr=[np.array(medians) - np.array(lows),
                                          np.array(highs) - np.array(medians)],
                  fmt="o-", color=BLUE, lw=1.8, ms=6, capsize=3,
                  ecolor=GREY, elinewidth=1, zorder=4)
    left.scatter(counts, r2, s=16, color=BLUE, alpha=0.35,
                 edgecolor="none", zorder=3)
    left.set_xscale("log")
    # per barcode: the sweep is computed barcode by barcode, over the barcodes
    # with both counts positive
    left.set_xlabel("Median count of the numerator, per barcode")
    left.set_ylabel("Numerator–denominator $R^2$")
    left.set_title("Counts set the shared variance")
    left.set_ylim(-0.05, 1.0)
    left.axhline(0, color=GREY, lw=0.6)
    bare(left)
    panel_label(left, "a")

    right.scatter(r2, removed, s=16, color=ORANGE, alpha=0.6,
                  edgecolor="none", zorder=3)
    sl, ic, _, _, _ = stats.linregress(r2, removed)
    grid = np.linspace(0, 0.95, 50)
    right.plot(grid, ic + sl * grid, "--", color="k", lw=1.1, alpha=0.7)
    right.axhline(0, color=GREY, lw=0.8, ls=":")
    crossing = -ic / sl if sl else float("nan")
    if 0 < crossing < 1:
        right.axvline(crossing, color=RED, lw=0.9, ls=":")
        right.text(crossing + 0.02, -95, f"changes sign\nat $R^2$ ≈ {crossing:.2f}",
                   fontsize=7.5, color=RED, va="center")
    right.set_xlabel("Numerator–denominator $R^2$")
    right.set_ylabel("Variance removed by the division (%)")
    right.set_title("The division adds variance at low $R^2$")
    bare(right)
    panel_label(right, "b")

    figure.tight_layout()
    save(figure, "figure1")
    plt.close(figure)


# --------------------------------------------------------------- figure 2
def figure2() -> None:
    """What the ratio keeps, against how much the two conditions share."""
    rows = [row for row in replicate_points() if row["kept"] is not None]
    r2 = np.array([row["r2"] for row in rows])
    numerator = np.array([row["rho_numerator"] for row in rows])
    ratio = np.array([row["rho_ratio"] for row in rows])
    # The change the division makes, which is a difference of two correlations
    # rather than their ratio: it is stable when the numerator's own agreement
    # is small, and it is bounded, so no point has to be drawn at the axis limit.
    difference = ratio - numerator

    figure, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.1),
                                         gridspec_kw={"width_ratios": [1.35, 1]})

    left.scatter(r2, difference, s=18, color=BLUE, alpha=0.65,
                 edgecolor="none", zorder=3)
    # the AAV2 marker is derived from its own artifact rather than transcribed
    aav2 = json.loads((LIT / "escape_ratio_artifact.json").read_text(encoding="utf-8"))
    star_x = aav2["shared_variance"]
    star_y = (aav2["replicate_spearman_escape"]
              - aav2["replicate_spearman_antibody"])
    left.scatter([star_x], [star_y], s=110, marker="*", color=RED, zorder=6,
                 edgecolor="white", linewidth=0.5)
    sl, ic, _, _, _ = stats.linregress(r2, difference)
    grid = np.linspace(0, 1, 50)
    left.plot(grid, ic + sl * grid, "--", color="k", lw=1.1, alpha=0.7)
    left.axhline(0, color=GREY, lw=0.8, ls=":")
    left.text(0.56, 0.035, "the division changes nothing", fontsize=7.5, color=GREY)
    rho = stats.spearmanr(r2, difference)
    left.set_xlabel("Numerator–denominator $R^2$")
    left.set_ylabel("Change in cross-library agreement\n(ratio $\\rho$ − numerator $\\rho$)")
    left.set_title(f"$\\rho$ = {signed(rho.statistic)}, $p$ = {p_value(rho.pvalue)}, "
                   f"n = {len(rows)}")
    left.legend([Line2D([], [], marker="o", ls="", ms=6, color=BLUE),
                 Line2D([], [], marker="*", ls="", ms=11, color=RED)],
                [f"{len(rows)} conditions, "
                 f"{len({row['dataset'] for row in rows})} datasets", "AAV2 A20"],
                frameon=False, loc="upper right")
    bare(left)
    panel_label(left, "a")

    half = np.median(r2)
    groups = [~ (r2 >= half), r2 >= half]
    names = [f"$R^2$ < {half:.2f}\n(n = {int(groups[0].sum())})",
             f"$R^2$ ≥ {half:.2f}\n(n = {int(groups[1].sum())})"]
    num_med = [np.median(numerator[g]) for g in groups]
    rat_med = [np.median(ratio[g]) for g in groups]
    positions = np.arange(2)
    right.bar(positions - 0.19, num_med, 0.36, label="numerator",
              color=BLUE, edgecolor="none")
    right.bar(positions + 0.19, rat_med, 0.36, label="ratio",
              color=ORANGE, edgecolor="none")
    for index in range(2):
        right.text(index - 0.19, num_med[index] + 0.008, f"{num_med[index]:.3f}",
                   ha="center", fontsize=7.5)
        right.text(index + 0.19, rat_med[index] + 0.008, f"{rat_med[index]:.3f}",
                   ha="center", fontsize=7.5)
    right.set_xticks(positions)
    right.set_xticklabels(names)
    right.set_ylabel("Median Spearman agreement")
    right.set_ylim(0, 0.52)
    # "opposite answers" was the first title; the low-R2 half's advantage
    # depends on the zero-count rule (Figure S2), so the panel is labelled with
    # the rule it was drawn under
    right.set_title("Two regimes, default zero-count rule")
    right.legend(frameon=False)
    bare(right)
    panel_label(right, "b")

    figure.tight_layout()
    save(figure, "figure2")
    plt.close(figure)


# --------------------------------------------------------------- figure 3
def figure3() -> None:
    """The AAV2 A20 endpoint, which is the field's benchmark."""
    payload = json.loads(
        (LIT / "escape_ratio_artifact.json").read_text(encoding="utf-8"))

    figure, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.1))

    labels = ["numerator\n(antibody)", "ratio\n(escape)"]
    total = [payload["var_log_antibody"], payload["var_log_escape"]]
    shared = [payload["disagreement_antibody"] / 2,
              payload["disagreement_escape"] / 2]
    positions = np.arange(2)
    left.bar(positions, total, 0.5, color=BLUE, label="total variance", edgecolor="none")
    left.bar(positions, shared, 0.5, color=RED, alpha=0.85,
             label="variance between replicate measurements", edgecolor="none")
    for index in range(2):
        left.text(index, total[index] + 0.08, f"{total[index]:.2f}",
                  ha="center", fontsize=8)
    left.set_xticks(positions)
    left.set_xticklabels(labels)
    left.set_ylabel("Variance of $\\log$ frequency")
    left.set_title("The division removes variance, not disagreement")
    # Headroom so the total-variance label clears the legend above it.
    left.set_ylim(0, 5.6)
    left.legend(frameon=False, loc="upper right", borderaxespad=0.4)
    bare(left)
    panel_label(left, "a")

    overlap = payload["overlap"]
    keys = ["definition_vs_estimated_exponent", "definition_vs_antibody_alone",
            "definition_vs_packaging_filtered"]
    names = ["exponent fitted\nto the data", "numerator alone\n(no division)",
             "denominator above\nits median"]
    values = [overlap[key] for key in keys]
    bars = right.barh(np.arange(3), values, 0.55, color=ORANGE, edgecolor="none")
    right.axvline(25, color=GREY, lw=0.9, ls=":")
    # The gap between the second and third bars is empty to the right of the
    # dotted line, which is the only place the label fits without colliding
    # with a title, a tick or a value label.
    right.text(25.6, 1.72, "full agreement", fontsize=7.5, color=GREY,
               va="center", ha="left")
    for bar, value in zip(bars, values):
        right.text(value + 0.5, bar.get_y() + bar.get_height() / 2,
                   f"{value}/25  ({100 * (25 - value) / 25:.0f}% replaced)",
                   va="center", fontsize=8)
    right.set_yticks(np.arange(3))
    right.set_yticklabels(names)
    right.set_xlim(0, 34)
    right.set_xlabel("Candidate positions shared with the published definition")
    right.set_title("How much of a top-25 list the definition decides")
    right.invert_yaxis()
    bare(right)
    panel_label(right, "b")

    figure.tight_layout()
    save(figure, "figure3")
    plt.close(figure)


# --------------------------------------------------------- supplementary
def figure_s1() -> None:
    """Every dataset's sweep, so the aggregate is not a single curve in disguise."""
    records = json.loads((LIT / "dms_sweep.json").read_text(encoding="utf-8"))
    records = [record for record in records if record.get("curve")]
    columns = 4
    rows = int(np.ceil(len(records) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(7.2, 1.75 * rows),
                                sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for axes_i, record in zip(axes, records):
        # joined from the lowest count to the highest: in the stored order, which
        # is that of the file names, "..._10.0-1" comes before "..._1.0-1", and
        # the line crossed itself instead of tracing the sweep
        points = sorted(record["curve"], key=lambda point: point["median_antibody_count"])
        x = [point["median_antibody_count"] for point in points]
        y = [point["r2"] for point in points]
        axes_i.plot(x, y, "o-", color=BLUE, ms=4, lw=1.1)
        axes_i.set_xscale("log")
        # a title wider than its panel wraps rather than being cut mid-word
        # ("Influenza H3 (Massachusett")
        axes_i.set_title(textwrap.fill(record["label"], 27), fontsize=7.5)
        axes_i.set_ylim(-0.05, 1.0)
        axes_i.axhline(0, color=GREY, lw=0.5)
        bare(axes_i)
    # hidden rather than switched off: with shared axes, the tick updates that
    # follow switched the unused panel's frame back on
    for axes_i in axes[len(records):]:
        axes_i.set_visible(False)
    # one label for the shared axis.  Per-panel labels were first placed by
    # counting back four panels from the last record, which with eleven records
    # put two of them under the middle row; and the full wording does not fit
    # under a panel at all.
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.supxlabel("Median count of the numerator, per barcode", fontsize=8, y=0.012)
    for index in range(0, len(records), columns):
        axes[index].set_ylabel("$R^2$")
    save(figure, "figureS1")
    plt.close(figure)


def figure_s2() -> None:
    """Does the diagnostic survive the zero counts it drops?

    Both panels read the zero-count sensitivity artifact, so the five rules are
    the same five in each.  (a) The sweep: a pseudocount returns the
    worst-measured variants, which raises R2 in the depleted bins and lowers it
    in the well-counted ones.  (b) The replicate test: the cost at high R2 is
    the same under every rule, and the advantage at low R2 is not.
    """
    zero = json.loads((LIT / "zero_count_sensitivity.json").read_text(encoding="utf-8"))
    names = list(zero["sweep"]["summary"])
    labels = {"committed": "default (both counts positive)", "variant_positive": "variant positive",
              "pseudocount_1": "pseudocount 1", "pseudocount_half": "pseudocount 0.5",
              "counts_ge_10": "at least 10 counts"}
    colours = [INK, GREEN, ORANGE, YELLOW, RED]
    # the lower edge of every bin; the last bin is open upwards, which JSON
    # cannot hold, so its upper edge is implied rather than read
    edges = zero["sweep"]["bins"]["edges"]
    counts = zero["sweep"]["bins"]["n"]
    centres = np.arange(len(counts))

    figure, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.2),
                                         gridspec_kw={"width_ratios": [1.25, 1]})
    for name, colour in zip(names, colours):
        left.plot(centres, zero["sweep"]["bins"][name], "o-", color=colour, lw=1.4, ms=4.5,
                  label=labels[name])
    bin_labels = [f"{low:g}–{edges[index + 1]:g}" if index + 1 < len(edges) else f"> {low:g}"
                  for index, low in enumerate(edges)]
    left.set_xticks(centres)
    left.set_xticklabels([f"{label}\nn = {n}" for label, n in zip(bin_labels, counts)], fontsize=7.5)
    left.set_xlabel("Default median positive count per barcode")
    left.set_ylabel("Median numerator–denominator $R^2$")
    left.set_ylim(0, 1.0)
    left.set_title("The sweep: a pseudocount moves $R^2$ both ways")
    left.legend(frameon=False, fontsize=6.8, loc="lower right")
    bare(left)
    panel_label(left, "a")

    width = 0.36
    for index, (name, colour) in enumerate(zip(names, colours)):
        halves = zero["replicate"]["summary"][name]["halves"]
        low, high = halves["below_median"]["difference_median"], halves["above_median"]["difference_median"]
        right.bar(index - width / 2, low, width, color=colour, edgecolor="none")
        right.bar(index + width / 2, high, width, color=colour, alpha=0.55, edgecolor="none")
        right.text(index - width / 2, low + (0.012 if low >= 0 else -0.012), signed(low),
                   ha="center", va="bottom" if low >= 0 else "top", fontsize=7)
        right.text(index + width / 2, high - 0.012, signed(high), ha="center", va="top", fontsize=7)
    right.axhline(0, color=GREY, lw=0.8)
    right.set_xticks(range(len(names)))
    # turned: side by side, the five rule names overlapped each other
    right.set_xticklabels(["default", "variant positive", "pseudocount 1", "pseudocount 0.5",
                           "at least 10 counts"], fontsize=7.5, rotation=25, ha="right")
    right.set_ylabel("Median (ratio $\\rho$ − numerator $\\rho$)")
    right.set_ylim(-0.40, 0.38)
    right.set_title("The replicate test: cost is robust, advantage is not")
    right.legend([plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=GREY, alpha=0.55)],
                 [f"$R^2$ below the rule's median", f"$R^2$ above it"], frameon=False, fontsize=7,
                 loc="upper left")
    bare(right)
    panel_label(right, "b")

    figure.tight_layout()
    save(figure, "figureS2")
    plt.close(figure)


def figure_s3() -> None:
    """Where each virus sits, by condition.

    The vertical jitter is seeded.  It was not, so this figure -- alone among
    the five -- could not be regenerated: two copies of the repository held
    different bytes for it purely because they were rendered at different
    moments, which reads like stale data and is not.
    """
    rng = np.random.default_rng(0)
    rows = [row for row in replicate_points() if row["kept"] is not None]
    names = full_dataset_labels()
    order = sorted({row["dataset"] for row in rows},
                   key=lambda name: np.median([row["r2"] for row in rows
                                               if row["dataset"] == name]))
    figure, axes = plt.subplots(figsize=(7.2, 2.9))
    for index, name in enumerate(order):
        values = [row["r2"] for row in rows if row["dataset"] == name]
        axes.scatter(values, np.full(len(values), index) + rng.uniform(-0.12, 0.12, len(values)),
                     s=18, color=BLUE, alpha=0.6, edgecolor="none")
        axes.scatter([np.median(values)], [index], marker="|", s=380,
                     color=RED, zorder=5, linewidth=1.6)
    axes.set_yticks(range(len(order)))
    # the whole name: the stored label is cut at 30 characters
    axes.set_yticklabels([names.get(name, name) for name in order], fontsize=7)
    axes.set_xlabel("Numerator–denominator $R^2$")
    axes.set_xlim(-0.03, 1.0)
    axes.axvline(np.median([row["r2"] for row in rows]), color=GREY, lw=0.8, ls=":")
    axes.set_title("Red bar: median per dataset")
    bare(axes)
    figure.tight_layout()
    save(figure, "figureS3")
    plt.close(figure)


if __name__ == "__main__":
    figure1()
    figure2()
    figure3()
    figure_s1()
    figure_s2()
    figure_s3()
    # a figure from an earlier numbering would otherwise sit beside the new
    # ones; there was none to remove here, but the check costs one line
    for path in FIGS.glob("figureS*.png"):
        if path.name not in {"figureS1.png", "figureS2.png", "figureS3.png"}:
            path.unlink()
            print(f"removed stale {path.name}")
    for name in ("figure1", "figure2", "figure3", "figureS1", "figureS2", "figureS3"):
        path = FIGS / f"{name}.png"
        print(f"wrote {path.name}  ({path.stat().st_size / 1024:.0f} KB)")
