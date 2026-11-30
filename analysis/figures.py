"""Figures of the v0.2 report, drawn from summary tables.

Every function takes tidy tables produced by :mod:`analysis.report` and writes
one PNG. Colours follow a fixed role assignment: categorical series take the
slots of ``SERIES`` in order, polarity (a difference around zero) uses the
blue-grey-red diverging map, and text is always drawn in the text inks.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

SURFACE = "#ffffff"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9c9c9c"
# Categorical slots in their validated order; never cycled or reordered.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
# Negative differences are red, positive blue, zero neutral grey.
DIVERGING = LinearSegmentedColormap.from_list("red_grey_blue", ["#ec4647", "#efefef", "#257de0"])
VERDICT_MARK = {"gain": "▲", "harm": "▼", "equivalent": "=", "undetermined": "·", "no data": ""}


def style():
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "axes.linewidth": 1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 1,
            "grid.linestyle": "-",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "text.color": TEXT,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 2,
            "lines.markersize": 6.5,
            "lines.markeredgecolor": SURFACE,
            "lines.markeredgewidth": 1.5,
            "lines.solid_capstyle": "round",
            "figure.dpi": 150,
            "savefig.dpi": 150,
        }
    )


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def phase_diagram(cells, path, title, x="n_min", y="r", x_label=None, y_label=None):
    """Heatmaps of a paired difference over a two-factor grid, one panel per family.

    ``cells`` needs ``family``, the two grid columns, ``mean``, ``verdict``,
    ``significant`` (FDR-adjusted) and ``constructed`` (the result is fixed by
    the design, not by the data). Each cell shows its mean and verdict mark;
    constructed cells are hatched.
    """
    style()
    families = list(dict.fromkeys(cells["family"]))
    limit = max(0.01, float(np.nanmax(np.abs(cells["mean"]))))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    fig, axes = plt.subplots(
        1, len(families), figsize=(4.6 * len(families) + 0.8, 3.4), squeeze=False, sharey=True
    )
    for ax, family in zip(axes[0], families):
        part = cells[cells["family"] == family]
        xs, ys = sorted(part[x].unique()), sorted(part[y].unique())
        ax.set_xlim(0, len(xs))
        ax.set_ylim(0, len(ys))
        for row in part.itertuples():
            i, j = xs.index(getattr(row, x)), ys.index(getattr(row, y))
            shade = DIVERGING(norm(row.mean)) if np.isfinite(row.mean) else "#f7f7f7"
            ax.add_patch(Rectangle((i, j), 1, 1, facecolor=shade, edgecolor=SURFACE, linewidth=2))
            if row.constructed:
                ax.add_patch(
                    Rectangle(
                        (i, j), 1, 1, fill=False, hatch="////", edgecolor=NEUTRAL, linewidth=0
                    )
                )
            if np.isfinite(row.mean):
                mark = VERDICT_MARK.get(row.verdict, "")
                star = "*" if row.significant else ""
                ax.text(
                    i + 0.5,
                    j + 0.5,
                    f"{row.mean:+.3f}{star}\n{mark}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=TEXT,
                    bbox=dict(facecolor=SURFACE, alpha=0.75, edgecolor="none", pad=1.2)
                    if row.constructed
                    else None,
                )
        ax.set_xticks(np.arange(len(xs)) + 0.5, [f"{v:g}" for v in xs])
        ax.set_yticks(np.arange(len(ys)) + 0.5, [f"{v:g}" for v in ys])
        ax.set_xlabel(x_label or x)
        ax.set_title(family)
        ax.grid(False)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0][0].set_ylabel(y_label or y)
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING)
    bar = fig.colorbar(mappable, ax=axes[0].tolist(), fraction=0.035, pad=0.03)
    bar.set_label("mean paired ΔAP (blue: arm better, red: reference better)", color=MUTED)
    bar.outline.set_visible(False)
    handles = [
        Patch(facecolor=SURFACE, edgecolor=NEUTRAL, hatch="////", label="fixed by construction")
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, -0.1), ncol=1)
    fig.text(
        0.36,
        -0.075,
        "▲ gain   ▼ harm   = equivalent   · undetermined   (interval vs ROPE ±0.005)   "
        "* FDR q < 0.05",
        fontsize=8,
        color=MUTED,
    )
    fig.suptitle(title, x=0.06, ha="left", fontsize=11, fontweight="bold")
    return _save(fig, path)


def contrast_forest(table, path, title, rope=0.005):
    """Interval plot of the pre-specified contrasts, one panel per cell.

    ``table`` needs ``panel``, ``contrast``, ``label``, ``mean``, ``ci_low``,
    ``ci_high`` and ``verdict``. The grey band is the ROPE.
    """
    style()
    panels = list(dict.fromkeys(table["panel"]))
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(4.4 * len(panels), 0.42 * table["contrast"].nunique() + 1.6),
        squeeze=False,
        sharey=True,
        sharex=True,
    )
    order = list(dict.fromkeys(table["contrast"]))[::-1]
    labels = table.drop_duplicates("contrast").set_index("contrast")["label"]
    for ax, panel in zip(axes[0], panels):
        part = table[table["panel"] == panel].set_index("contrast")
        ax.axvspan(-rope, rope, color="#efefef", zorder=0)
        ax.axvline(0, color=NEUTRAL, linewidth=1)
        for position, name in enumerate(order):
            if name not in part.index or not np.isfinite(part.loc[name, "mean"]):
                continue
            row = part.loc[name]
            ax.plot([row.ci_low, row.ci_high], [position, position], color=SERIES[0])
            ax.plot(row["mean"], position, "o", color=SERIES[0])
            ax.annotate(
                row.verdict,
                (1.0, position),
                xycoords=("axes fraction", "data"),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=TEXT,
            )
        ax.set_yticks(range(len(order)), [f"{name}  {labels[name]}" for name in order])
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_title(panel)
        ax.set_xlabel("paired ΔAP")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, fontweight="bold")
    fig.text(
        0.02,
        -0.02,
        f"Grey band: ROPE ±{rope}. Bars: family-wise corrected BCa intervals.",
        fontsize=8,
        color=MUTED,
    )
    fig.subplots_adjust(wspace=0.45)
    return _save(fig, path)


def spread_curve(curve, points, path, title):
    """AP of SMOTE as its spread varies, with other arms overlaid as labelled points.

    ``curve``: ``panel``, ``spread``, ``ap`` (one row per spread level, ordered).
    ``points``: ``panel``, ``arm``, ``spread``, ``ap``, ``ap_low``, ``ap_high``.
    """
    style()
    panels = list(dict.fromkeys(curve["panel"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.5 * len(panels), 3.2), squeeze=False)
    arms = list(dict.fromkeys(points["arm"]))
    for ax, panel in zip(axes[0], panels):
        line = curve[curve["panel"] == panel].sort_values("spread")
        ax.plot(line["spread"], line["ap"], "-o", color=NEUTRAL, label="SMOTE at spread s")
        for index, arm in enumerate(arms):
            row = points[(points["panel"] == panel) & (points["arm"] == arm)]
            if not len(row):
                continue
            row = row.iloc[0]
            ax.errorbar(
                row.spread,
                row.ap,
                yerr=[[row.ap - row.ap_low], [row.ap_high - row.ap]],
                fmt=MARKERS[index + 1],
                color=SERIES[index],
                ecolor=SERIES[index],
                elinewidth=1.5,
                markersize=8,
                label=arm,
                zorder=3,
            )
        ax.set_title(panel)
        ax.set_xlabel("spread (distance to nearest minority row / neighbour scale)")
        ax.set_xlim(left=-0.01)
    axes[0][0].set_ylabel("AP (mean of kNN, RF, HGB)")
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower left", bbox_to_anchor=(0.02, -0.08), ncol=len(names))
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, fontweight="bold")
    return _save(fig, path)


def series_lines(
    table,
    path,
    title,
    x,
    y,
    series,
    x_label,
    y_label,
    low=None,
    high=None,
    panel=None,
    categorical_x=True,
    logx=False,
    logy=False,
    labels=None,
):
    """Lines of ``y`` over ``x`` for up to eight series, optionally in small multiples."""
    style()
    panels = list(dict.fromkeys(table[panel])) if panel else [None]
    names = list(dict.fromkeys(table[series]))
    if len(names) > len(SERIES):
        raise ValueError("More series than categorical slots; fold or facet them.")
    fig, axes = plt.subplots(
        1, len(panels), figsize=(4.2 * len(panels), 3.3), squeeze=False, sharey=not logy
    )
    for ax, name in zip(axes[0], panels):
        part = table if name is None else table[table[panel] == name]
        levels = sorted(part[x].unique())
        for index, key in enumerate(names):
            rows = part[part[series] == key].sort_values(x)
            if not len(rows):
                continue
            xs = [levels.index(v) for v in rows[x]] if categorical_x else rows[x].to_numpy()
            ax.plot(
                xs,
                rows[y],
                marker=MARKERS[index],
                color=SERIES[index],
                label=(labels or {}).get(key, key),
            )
            if low and high:
                ax.fill_between(
                    xs, rows[low], rows[high], color=SERIES[index], alpha=0.1, linewidth=0
                )
        if categorical_x:
            ax.set_xticks(range(len(levels)), [f"{v:g}" for v in levels])
        if logx:
            ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        if name is not None:
            ax.set_title(str(name))
        ax.set_xlabel(x_label)
    axes[0][0].set_ylabel(y_label)
    handles, legend_names = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_names,
        loc="lower left",
        bbox_to_anchor=(0.02, -0.02 - 0.05 * ((len(legend_names) - 1) // 4 + 1)),
        ncol=min(4, len(legend_names)),
    )
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, fontweight="bold")
    return _save(fig, path)


def stacked_shares(table, path, title, category, parts, labels, panel=None, x_label=""):
    """Stacked columns of shares that sum to one (generation paths per cell)."""
    style()
    panels = list(dict.fromkeys(table[panel])) if panel else [None]
    fig, axes = plt.subplots(
        1, len(panels), figsize=(3.4 * len(panels), 3.1), squeeze=False, sharey=True
    )
    for ax, name in zip(axes[0], panels):
        part = table if name is None else table[table[panel] == name]
        part = part.sort_values(category)
        positions = np.arange(len(part))
        bottom = np.zeros(len(part))
        for index, column in enumerate(parts):
            values = part[column].to_numpy(float)
            ax.bar(
                positions,
                values,
                bottom=bottom,
                width=0.5,
                color=SERIES[index],
                edgecolor=SURFACE,
                linewidth=1.5,
                label=labels[index],
            )
            bottom += values
        ax.set_xticks(positions, [f"{v:g}" for v in part[category]])
        ax.set_ylim(0, 1)
        ax.set_xlabel(x_label)
        ax.grid(axis="x", visible=False)
        if name is not None:
            ax.set_title(str(name))
    axes[0][0].set_ylabel("share of synthetic rows")
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower left", bbox_to_anchor=(0.02, -0.08), ncol=len(names))
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, fontweight="bold")
    return _save(fig, path)


def critical_difference(ranks, critical_difference, path, title, highlight=()):
    """Demsar critical-difference diagram of average ranks (1 = best)."""
    style()
    ranks = ranks.sort_values()
    count = len(ranks)
    fig, ax = plt.subplots(figsize=(7.4, 0.3 * count + 1.6))
    low, high = 1, max(count, int(np.ceil(ranks.max())))
    ax.set_xlim(low - 0.2, high + 0.2)
    ax.set_ylim(-(count / 2 + 1.5), 1.6)
    ax.hlines(0, low, high, color=TEXT, linewidth=1)
    for tick in range(low, high + 1):
        ax.vlines(tick, 0, 0.12, color=TEXT, linewidth=1)
        ax.text(tick, 0.25, str(tick), ha="center", va="bottom", fontsize=8, color=MUTED)
    half = (count + 1) // 2
    for index, (name, rank) in enumerate(ranks.items()):
        left = index < half
        level = -(index + 1) * 0.55 if left else -(count - index) * 0.55
        edge = low - 0.15 if left else high + 0.15
        colour = SERIES[0] if name in highlight else NEUTRAL
        ax.plot([rank, rank, edge], [0, level, level], color=colour, linewidth=1.2)
        ax.plot(rank, 0, "o", color=colour, markersize=5)
        ax.text(
            edge,
            level,
            f"{name} ({rank:.2f})" if left else f"({rank:.2f}) {name}",
            ha="right" if left else "left",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    if np.isfinite(critical_difference):
        ax.plot([low, low + critical_difference], [1.15, 1.15], color=TEXT, linewidth=2)
        ax.text(
            low + critical_difference / 2,
            1.25,
            f"CD = {critical_difference:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
        # Bars join maximal groups of methods whose ranks differ by less than the CD.
        values = ranks.to_numpy()
        groups, start = [], 0
        for end in range(count):
            while values[end] - values[start] > critical_difference:
                start += 1
            if end > start and (not groups or groups[-1][0] != start):
                groups.append([start, end])
            elif end > start:
                groups[-1][1] = end
        for depth, (start, end) in enumerate(groups):
            height = -0.18 - 0.11 * (depth % 3)
            ax.plot(
                [values[start] - 0.03, values[end] + 0.03],
                [height, height],
                color=TEXT,
                linewidth=3,
                solid_capstyle="butt",
            )
    ax.axis("off")
    ax.set_title(title)
    return _save(fig, path)


def labelled_scatter(
    table, path, title, x, y, label, x_label, y_label, highlight=(), logx=True, frontier=True
):
    """Scatter with every point named; highlighted points are blue, the rest grey."""
    style()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    emphasised = table[label].isin(highlight)
    ax.plot(
        table.loc[~emphasised, x],
        table.loc[~emphasised, y],
        "o",
        color=NEUTRAL,
        label="comparators",
    )
    ax.plot(
        table.loc[emphasised, x],
        table.loc[emphasised, y],
        "s",
        color=SERIES[0],
        label="ATS arms",
        markersize=7.5,
    )
    if frontier:
        ordered = table.sort_values(x)
        best = np.maximum.accumulate(ordered[y].to_numpy())
        keep = ordered[y].to_numpy() >= best
        ax.step(
            ordered.loc[keep, x],
            ordered.loc[keep, y],
            where="post",
            color=GRID,
            linewidth=1.5,
            zorder=0,
            label="Pareto front",
        )
    for row in table.itertuples():
        ax.annotate(
            getattr(row, label),
            (getattr(row, x), getattr(row, y)),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7,
            color=TEXT,
        )
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.legend(loc="lower right")
    return _save(fig, path)


def dot_intervals(
    table, path, title, label, value, low, high, group, x_label, rope=0.005, group_labels=None
):
    """Sorted dot plot with intervals, coloured by a two-level prior classification."""
    style()
    table = table.sort_values(value)
    fig, ax = plt.subplots(figsize=(6.4, 0.24 * len(table) + 1.4))
    ax.axvspan(-rope, rope, color="#efefef", zorder=0)
    ax.axvline(0, color=NEUTRAL, linewidth=1)
    levels = list(dict.fromkeys(sorted(table[group].unique(), reverse=True)))
    for index, level in enumerate(levels):
        part = table[table[group] == level]
        positions = [list(table[label]).index(name) for name in part[label]]
        colour = SERIES[0] if index == 0 else NEUTRAL
        ax.hlines(positions, part[low], part[high], color=colour, linewidth=1.5)
        ax.plot(
            part[value],
            positions,
            MARKERS[index],
            color=colour,
            label=(group_labels or {}).get(level, str(level)),
        )
    ax.set_yticks(range(len(table)), table[label])
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(x_label)
    ax.set_title(title)
    ax.legend(loc="lower right")
    return _save(fig, path)
