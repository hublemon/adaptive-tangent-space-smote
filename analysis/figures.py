"""Figures of the v0.2 report, drawn from summary tables.

Every function takes tidy tables produced by :mod:`analysis.report` and writes
one PNG. Colours follow a fixed role assignment: categorical series take the
slots of ``SERIES`` in order, polarity (a difference around zero) uses the
red-grey-blue diverging map, and text is always drawn in the text inks.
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
VERDICT_NOTE = (
    "▲ gain   ▼ harm   = equivalent   · undetermined   (95% interval vs ROPE ±0.005)   "
    "* FDR q < 0.05"
)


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


def _finish(fig, path, title, handles=None, names=None, note=None, columns=4):
    """Title above, legend and note below the axes (in inches from them), then save."""
    height = fig.get_figheight()
    top = max(ax.get_position().y1 for ax in fig.axes)
    bottom = min(ax.get_position().y0 for ax in fig.axes)
    fig.suptitle(
        title, x=0.01, y=top + 0.45 / height, ha="left", va="bottom", fontsize=11, fontweight="bold"
    )
    cursor = bottom - 0.55 / height
    if handles:
        per_row = min(columns, len(names))
        fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.01, cursor), ncol=per_row)
        cursor -= (0.22 * int(np.ceil(len(names) / per_row)) + 0.08) / height
    if note:
        fig.text(0.01, cursor, note, fontsize=8, color=MUTED, ha="left", va="top")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def phase_diagram(
    cells,
    path,
    title,
    x="n_min",
    y="r",
    x_label=None,
    y_label=None,
    bar_label="mean paired ΔAP",
    marks=None,
    note=VERDICT_NOTE,
):
    """Heatmaps of a paired difference over a two-factor grid, one panel per family.

    ``cells`` needs ``family``, the two grid columns, ``mean``, ``verdict``,
    ``significant`` (FDR-adjusted) and ``constructed`` (the result is fixed by
    the design, not by the data). Each cell shows its mean and the mark of its
    verdict; constructed cells are hatched.
    """
    style()
    marks = VERDICT_MARK if marks is None else marks
    families = list(dict.fromkeys(cells["family"]))
    limit = max(0.01, float(np.nanmax(np.abs(cells["mean"]))))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    fig, axes = plt.subplots(
        1, len(families), figsize=(4.4 * len(families) + 1.0, 3.3), squeeze=False, sharey=True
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
                star = "*" if row.significant else ""
                ax.text(
                    i + 0.5,
                    j + 0.5,
                    f"{row.mean:+.3f}{star}\n{marks.get(row.verdict, '')}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=TEXT,
                    bbox=dict(facecolor=SURFACE, alpha=0.8, edgecolor="none", pad=1.2)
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
    bar.set_label(bar_label, color=MUTED)
    bar.outline.set_visible(False)
    handles = None
    if cells["constructed"].any():
        handles = [Patch(facecolor=SURFACE, edgecolor=NEUTRAL, hatch="////")]
    return _finish(fig, path, title, handles, ["fixed by construction"] if handles else None, note)


def contrast_forest(table, path, title, rope=0.005):
    """Interval plot of the pre-specified contrasts, one panel per cell.

    ``table`` needs ``panel``, ``contrast``, ``label``, ``mean``, ``ci_low``,
    ``ci_high`` and ``verdict``. The grey band is the ROPE.
    """
    style()
    panels = list(dict.fromkeys(table["panel"]))
    order = list(dict.fromkeys(table["contrast"]))[::-1]
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(4.6 * len(panels), 0.42 * len(order) + 1.2),
        squeeze=False,
        sharey=True,
        sharex=True,
    )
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
    fig.subplots_adjust(wspace=0.5)
    note = f"Grey band: ROPE ±{rope}. Bars: BCa intervals at the family-wise level 1 − 0.05/14."
    return _finish(fig, path, title, note=note)


def spread_curve(curve, points, path, title):
    """AP of SMOTE as its spread varies, with other arms overlaid as labelled points.

    ``curve``: ``panel``, ``spread``, ``ap`` (one row per spread level).
    ``points``: ``panel``, ``arm``, ``spread``, ``ap``, ``ap_low``, ``ap_high``.
    """
    style()
    panels = list(dict.fromkeys(curve["panel"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.0), squeeze=False)
    arms = list(dict.fromkeys(points["arm"]))
    for ax, panel in zip(axes[0], panels):
        line = curve[curve["panel"] == panel].sort_values("spread")
        ax.plot(line["spread"], line["ap"], "-o", color=NEUTRAL, label="SMOTE at spread s (0 to 1)")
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
        ax.set_xlabel("spread")
        ax.set_xlim(left=-0.01)
    axes[0][0].set_ylabel("AP (mean of kNN, RF, HGB)")
    fig.subplots_adjust(wspace=0.32)
    handles, names = axes[0][0].get_legend_handles_labels()
    note = (
        "Spread: mean distance from a synthetic row to the nearest training minority row, over "
        "the minority 5-NN scale. Bars: 95% BCa intervals of the arm's mean AP."
    )
    return _finish(fig, path, title, handles, names, note)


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
    note=None,
):
    """Lines of ``y`` over ``x`` for up to eight series, optionally in small multiples."""
    style()
    panels = list(dict.fromkeys(table[panel])) if panel else [None]
    names = list(dict.fromkeys(table[series]))
    if len(names) > len(SERIES):
        raise ValueError("More series than categorical slots; fold or facet them.")
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(max(6.4, 4.4 * len(panels)), 3.2),
        squeeze=False,
        sharey=not logy,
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
    if len(panels) > 1:
        seen = dict(zip(legend_names, handles))
        for ax in axes[0][1:]:
            for handle, name in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(name, handle)
        legend_names, handles = list(seen), list(seen.values())
    return _finish(fig, path, title, handles, legend_names, note, columns=3)


def stacked_shares(table, path, title, category, parts, labels, panel=None, x_label=""):
    """Stacked columns of shares that sum to one (generation paths per cell)."""
    style()
    panels = list(dict.fromkeys(table[panel])) if panel else [None]
    fig, axes = plt.subplots(
        1, len(panels), figsize=(3.6 * len(panels), 3.0), squeeze=False, sharey=True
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
                width=0.32,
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
    return _finish(fig, path, title, handles, names)


def critical_difference(ranks, critical_difference, path, title, highlight=()):
    """Demsar critical-difference diagram of average ranks (1 = best)."""
    style()
    ranks = ranks.sort_values()
    count = len(ranks)
    values = ranks.to_numpy()
    low, high = 1, max(count, int(np.ceil(ranks.max())))
    groups = []
    if np.isfinite(critical_difference):
        # Maximal runs of methods whose average ranks differ by less than the CD.
        for start in range(count):
            end = start
            while end + 1 < count and values[end + 1] - values[start] <= critical_difference:
                end += 1
            if end > start and not any(s <= start and end <= e for s, e in groups):
                groups.append((start, end))
    half = (count + 1) // 2
    step = 0.5
    offset = 0.25 + 0.12 * len(groups)
    depth = offset + half * step + 0.3
    fig, ax = plt.subplots(figsize=(7.8, 0.42 * (depth + 1.5)))
    ax.set_xlim(low - 0.2, high + 0.2)
    ax.set_ylim(-depth, 1.5)
    ax.hlines(0, low, high, color=TEXT, linewidth=1)
    for tick in range(low, high + 1):
        ax.vlines(tick, 0, 0.12, color=TEXT, linewidth=1)
        ax.text(tick, 0.22, str(tick), ha="center", va="bottom", fontsize=8, color=MUTED)
    if np.isfinite(critical_difference):
        ax.plot([low, low + critical_difference], [1.0, 1.0], color=TEXT, linewidth=2)
        ax.text(
            low + critical_difference / 2,
            1.1,
            f"critical difference = {critical_difference:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for level, (start, end) in enumerate(groups):
        y = -0.16 - 0.12 * level
        ax.plot(
            [values[start] - 0.03, values[end] + 0.03],
            [y, y],
            color=TEXT,
            linewidth=3,
            solid_capstyle="butt",
        )
    for index, (name, rank) in enumerate(ranks.items()):
        left = index < half
        y = -offset - ((index + 1) if left else (count - index)) * step
        edge = low - 0.15 if left else high + 0.15
        colour = SERIES[0] if name in highlight else NEUTRAL
        ax.plot([rank, rank, edge], [0, y, y], color=colour, linewidth=1.2)
        ax.plot(rank, 0, "o", color=colour, markersize=5)
        ax.text(
            edge,
            y,
            f"{name}  {rank:.2f} " if left else f" {rank:.2f}  {name}",
            ha="right" if left else "left",
            va="center",
            fontsize=8,
            color=TEXT,
        )
    ax.axis("off")
    note = (
        "Thick bars join methods whose average ranks differ by less than the critical difference. "
        "Blue: arms of this package."
    )
    return _finish(fig, path, title, note=note)


def labelled_scatter(
    table,
    path,
    title,
    x,
    y,
    label,
    x_label,
    y_label,
    highlight=(),
    logx=True,
    frontier=True,
    annotate=None,
    note=None,
):
    """Scatter of named points; highlighted points are blue, the rest grey.

    ``annotate`` limits the text labels to the given names (default: all).
    """
    style()
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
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
            label="best AP at or below this cost",
        )
    for row in table.itertuples():
        if annotate is not None and getattr(row, label) not in annotate:
            continue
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
    handles, names = ax.get_legend_handles_labels()
    return _finish(fig, path, title, handles, names, note)


def dot_intervals(
    table, path, title, label, value, low, high, group, x_label, rope=0.005, group_labels=None
):
    """Sorted dot plot with intervals, coloured by a two-level prior classification."""
    style()
    table = table.sort_values(value).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.6, 0.24 * len(table) + 1.2))
    ax.axvspan(-rope, rope, color="#efefef", zorder=0)
    ax.axvline(0, color=NEUTRAL, linewidth=1)
    levels = sorted(table[group].dropna().unique())
    for index, level in enumerate(levels):
        part = table[table[group] == level]
        colour = SERIES[0] if level == "gain" else NEUTRAL
        ax.hlines(part.index, part[low], part[high], color=colour, linewidth=1.5)
        ax.plot(
            part[value],
            part.index,
            MARKERS[index],
            color=colour,
            label=(group_labels or {}).get(level, str(level)),
        )
    ax.set_yticks(range(len(table)), table[label])
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(x_label)
    handles, names = ax.get_legend_handles_labels()
    note = f"Grey band: ROPE ±{rope}."
    return _finish(fig, path, title, handles, names, note)
