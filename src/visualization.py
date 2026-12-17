"""Figure functions of the article, drawn at printed size. Each takes computed numbers and returns a figure; none fits a
model or sets a threshold. FigureWriter checks the artwork rules, writes a vector PDF and records the provenance.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator

BLUE, VERMILION, BLACK = "#0072B2", "#D55E00", "#000000"  # Okabe-Ito colours, distinguishable in colour-vision deficiency
# Context series are drawn in greys so that the series a figure argues carries the colour (Hallmark data-viz rules).
# Both at least 3.4:1 on white (WCAG 2.1, 1.4.11); MUTED_LIGHT stays apart from BLUE in greyscale.
MUTED, MUTED_LIGHT = "#5E5E5E", "#8C8C8C"
TRAIN_GREY = "#BDBDBD"

# Axis labels and ticks of the inputs; ticks sit inside the sampled ranges so labels of neighbouring panels do not
# touch.
INPUT_AXIS_LABELS = {
    "coker_percent": "$w_{\\mathrm{coker}}$ (vol%)",
    "inlet_temp_c": "$T_{\\mathrm{in}}$ (°C)",
    "reactor_pressure_kpa": "$P$ (kPa)",
    "h2_flow_kgmole_h": "$F_{\\mathrm{H2}}$ (kmol/h)",   # one subscript level: a nested one prints at 4.4 pt
    "recycle_h2_purity_tee": "$y_{\\mathrm{H2}}$ (mol/mol)",
}
INPUT_AXIS_TICKS = {
    "coker_percent": (10, 20, 30),
    "inlet_temp_c": (285, 295, 305),
    "reactor_pressure_kpa": (2600, 3000, 3400),
    "h2_flow_kgmole_h": (800, 1600),   # two labels: three collide in a matrix panel
    "recycle_h2_purity_tee": (0.75, 0.85),
}


def _style_axis(ax: plt.Axes, n_ticks: int = 5) -> None:
    ax.tick_params(direction="in", length=2.5, width=0.6)
    ax.xaxis.set_major_locator(MaxNLocator(n_ticks))
    ax.yaxis.set_major_locator(MaxNLocator(n_ticks))


def _style_colorbar(bar: mpl.colorbar.Colorbar, label: str, ticks: list[float]) -> None:
    bar.set_label(label)
    bar.set_ticks(ticks)
    bar.outline.set_linewidth(0.6)
    bar.ax.tick_params(direction="in", length=2.5, width=0.6)
    bar.solids.set_rasterized(False)  # matplotlib rasterises colour bars with >= 50 steps; keep the PDF fully vector
    bar.solids.set_edgecolor("face")  # no hairline gaps between the vector colour steps


def _measure(fig: plt.Figure) -> dict[str, Any]:
    """Printed size, text sizes, thinnest line and rasterised artists, for the artwork check."""
    width_in, height_in = fig.get_size_inches()
    texts = [t for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip()]
    widths = [ln.get_linewidth() for ln in fig.findobj(mpl.lines.Line2D) if ln.get_visible() and ln.get_linewidth() > 0]
    return {
        "width_mm": round(float(width_in) * 25.4, 2),
        "height_mm": round(float(height_in) * 25.4, 2),
        "text_sizes_pt": sorted({round(t.get_fontsize(), 2) for t in texts}),
        # A subscript inside a subscript prints at 0.7^2 of the font size (4.4 pt at 9 pt), below the rule.
        "nested_subscripts": sum(1 for t in texts if re.search(r"_\{[^}]*_", t.get_text())),
        "min_line_width_pt": float(min(widths)) if widths else None,
        "rasterised_artists": sum(1 for a in fig.findobj() if getattr(a, "get_rasterized", lambda: False)()),
    }


class FigureWriter:
    """Writes <name>.pdf after the artwork check (text >= min_font_pt, lines >= min_line_pt, nothing rasterised) and
    records the provenance of all figures in one JSON file; fresh=True starts the record anew.
    """
    def __init__(
        self, figures_dir: str | Path, record_path: str | Path, min_font_pt: float, base_provenance: dict[str, Any],
        min_line_pt: float = 0.3, *, fresh: bool = False, png_dir: str | Path | None = None,
    ) -> None:
        self.figures_dir, self.record_path = Path(figures_dir), Path(record_path)
        # Optional PNG copies for the Markdown report; the PDF stays the article figure.
        self.png_dir = None if png_dir is None else Path(png_dir)
        if fresh:
            self.record_path.unlink(missing_ok=True)
        self.min_font_pt, self.min_line_pt = min_font_pt, min_line_pt
        self.base_provenance = dict(base_provenance)

    def save(self, fig: plt.Figure, name: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Check the artwork rules, write <name>.pdf and update the provenance; dpi affects raster layers only."""
        check = _measure(fig)
        thin = check["min_line_width_pt"] is not None and check["min_line_width_pt"] < self.min_line_pt
        if (min(check["text_sizes_pt"]) < self.min_font_pt or thin or check["rasterised_artists"]
                or check["nested_subscripts"]):
            plt.close(fig)
            raise ValueError(f"{name} violates the artwork rules: {check}")
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.figures_dir / f"{name}.pdf", format="pdf", dpi=1000, metadata={"CreationDate": None})
        if self.png_dir is not None:
            self.png_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(self.png_dir / f"{name}.png", format="png", dpi=200, facecolor="white")
        plt.close(fig)
        record = json.loads(self.record_path.read_text(encoding="utf-8")) if self.record_path.exists() else {}
        record.update(self.base_provenance)
        record.setdefault("figures", {})[name] = {"file": f"{name}.pdf", "compliance": check, **(extra or {})}
        record["figures"] = dict(sorted(record["figures"].items()))
        self.record_path.parent.mkdir(parents=True, exist_ok=True)
        self.record_path.write_text(json.dumps(record, indent=2, default=lambda v: v.tolist()), encoding="utf-8")
        print(f"wrote {name}.pdf")
        return check


def draw_input_coverage(
    inputs: pd.DataFrame,
    columns: list[str],
    *,
    expected: dict[str, dict[str, np.ndarray]] | None = None,
    support_lines: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]] | None = None,
    width_mm: float = 120.0,
) -> plt.Figure:
    """Scatter-plot matrix of the model inputs, mirrored above the diagonal, with histograms and the counts
    the design predicts (dashed; none for the purity reached, which is not sampled directly) on the diagonal and the
    sampled H2/HC limits (dash-dot). Axes span the sampled range plus 3 %. No legend; the caption names the line
    styles.
    """
    labels, ticks = INPUT_AXIS_LABELS, INPUT_AXIS_TICKS
    limits = {}
    for c in columns:
        lo, hi = float(inputs[c].min()), float(inputs[c].max())
        limits[c] = (lo - 0.03 * (hi - lo), hi + 0.03 * (hi - lo))

    n = len(columns)
    fig = plt.figure(figsize=(width_mm / 25.4, width_mm / 25.4))
    grid = fig.add_gridspec(n, n, left=0.125, right=0.985, bottom=0.10, top=0.985, wspace=0.10, hspace=0.10)
    for i in range(n):
        for j in range(i + 1, n):   # upper triangle: the mirror of the lower one, every run in the pair
            ax = fig.add_subplot(grid[i, j])
            cx, cy = columns[j], columns[i]
            ax.scatter(inputs[cx], inputs[cy], s=0.6, c=BLUE, alpha=0.8, linewidths=0)
            for xs, ys in (support_lines or {}).get((cx, cy), []):
                ax.plot(xs, ys, color=BLACK, linewidth=0.8, linestyle="-.")
            for xs, ys in (support_lines or {}).get((cy, cx), []):
                ax.plot(ys, xs, color=BLACK, linewidth=0.8, linestyle="-.")
            ax.set_xlim(limits[cx])
            ax.set_ylim(limits[cy])
            ax.set_xticks(ticks[cx])
            ax.set_yticks(ticks[cy])
            ax.tick_params(direction="in", length=2.5, width=0.6, top=True, right=True, labelbottom=False,
                           labelleft=False)
            for side in ax.spines.values():
                side.set_linewidth(0.6)
    for i in range(n):
        for j in range(i + 1):
            ax = fig.add_subplot(grid[i, j])
            cx, cy = columns[j], columns[i]
            if i == j:
                ref = (expected or {}).get(cx)
                edges = ref["edges"] if ref is not None else np.linspace(*limits[cx], 21)
                counts, _ = np.histogram(inputs[cx].to_numpy(dtype=float), bins=edges)
                ax.stairs(counts, edges, fill=True, color="#D9D9D9", linewidth=0)
                ax.stairs(counts, edges, color="#4D4D4D", linewidth=0.5, baseline=None)
                top = float(counts.max())
                if ref is not None:
                    ax.stairs(ref["expected"], edges, color=BLACK, linewidth=0.8, linestyle="--", baseline=None)
                    top = max(top, float(ref["expected"].max()))
                ax.set_yticks([])
                if i == 0:
                    # The first row has no scatter panel on its left, so its histogram carries that row's scale; its
                    # top sits just above the highest tick.
                    lo_v, hi_v = limits[cy]
                    tick_top = max(ticks[cy])
                    ax.set_ylim(0.0, top / ((tick_top - lo_v) / (hi_v - lo_v) + 0.08))
                    scale = ax.twinx()
                    scale.set_ylim(limits[cy])
                    scale.set_yticks(ticks[cy])
                    scale.yaxis.tick_left()
                    scale.tick_params(direction="in", length=2.5, width=0.6, pad=2.5)
                    scale.spines["right"].set_visible(False)
                    for side in scale.spines.values():
                        side.set_linewidth(0.6)
                else:
                    ax.set_ylim(0.0, 1.35 * top)
            else:
                ax.scatter(inputs[cx], inputs[cy], s=0.6, c=BLUE, alpha=0.8, linewidths=0)
                for xs, ys in (support_lines or {}).get((cx, cy), []):
                    ax.plot(xs, ys, color=BLACK, linewidth=0.8, linestyle="-.")
                ax.set_ylim(limits[cy])
                ax.set_yticks(ticks[cy])
            ax.set_xlim(limits[cx])
            ax.set_xticks(ticks[cx])
            ax.tick_params(direction="in", length=2.5, width=0.6, pad=2.5, top=True, right=i != j,
                           labelbottom=i == n - 1, labelleft=(j == 0 and i > 0))
            for side in ax.spines.values():
                side.set_linewidth(0.6)
            if i == n - 1:
                ax.set_xlabel(labels[cx], labelpad=3)
            if j == 0:   # the first row names its variable too, so every row is labelled on the left
                ax.set_ylabel(labels[cy], labelpad=3)
                ax.yaxis.set_label_coords(-0.30, 0.5)   # one x position for every row label

    return fig


def draw_correlation_bubbles(
    pearson: pd.DataFrame,
    labels: list[str],
    *,
    spearman: pd.DataFrame | None = None,
    n_inputs: int = 4,
    width_mm: float = 144.0,
    cmap: str = "RdBu_r",
) -> plt.Figure:
    """Pearson r below the diagonal as numbers on cells coloured by r (diverging colour map) and Spearman rho as
    numbers above it; a heavy rule separates the inputs from the outputs.
    """
    n = len(labels)
    norm = mpl.colors.Normalize(vmin=-1.0, vmax=1.0)
    colormap = mpl.colormaps[cmap]
    width_in = width_mm / 25.4
    fig = plt.figure(figsize=(width_in, 0.86 * width_in))
    ax = fig.add_axes([0.10, 0.10, 0.76, 0.88])
    cax = fig.add_axes([0.885, 0.25, 0.022, 0.58])
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    ax.set_xticks(np.arange(-0.5, n - 0.5 + 1e-9, 1.0), minor=True)
    ax.set_yticks(np.arange(-0.5, n - 0.5 + 1e-9, 1.0), minor=True)
    ax.grid(which="minor", color="#D9D9D9", linewidth=0.4)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", direction="in", length=2.5, width=0.6)

    for i in range(n):
        for j in range(n):
            if i > j:
                r = float(pearson.iloc[i, j])
                # A cell coloured by r with the value printed on it: the number keeps the sign readable in greyscale.
                ax.add_patch(mpl.patches.Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor=colormap(norm(r)),
                                                   linewidth=0))
                text = "0.00" if abs(r) < 0.005 else f"{r:+.2f}".replace("-", "\N{MINUS SIGN}")
                ax.text(j, i, text, ha="center", va="center", color="white" if abs(r) > 0.6 else BLACK)
            elif i < j and spearman is not None:
                rho = float(spearman.iloc[i, j])
                text = "0.00" if abs(rho) < 0.005 else f"{rho:+.2f}".replace("-", "\N{MINUS SIGN}")
                ax.text(j, i, text, ha="center", va="center")
            elif i == j:
                ax.add_patch(mpl.patches.Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor="#F2F2F2", linewidth=0))
    rule = {"color": BLACK, "linewidth": 1.0}
    ax.plot([-0.5, n - 0.5], [n_inputs - 0.5, n_inputs - 0.5], **rule)
    ax.plot([n_inputs - 0.5, n_inputs - 0.5], [-0.5, n - 0.5], **rule)
    _style_colorbar(fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=colormap), cax=cax),
                    r"Pearson $r$ (lower triangle)", [-1.0, -0.5, 0.0, 0.5, 1.0])
    if spearman is not None:
        fig.text(0.862, 0.86, "Above the\ndiagonal:\nSpearman $\\rho$", ha="left", va="bottom")
    return fig


OUTPUT_SYMBOLS = {
    "product_sulfur_ppm": "$S_{\\mathrm{prod}}$",
    "product_nitrogen_ppm": "$N_{\\mathrm{prod}}$",
    "product_olefin_vol_pct": "$O_{\\mathrm{prod}}$",
    "ron_loss": "$\\Delta\\mathrm{RON}$",
    "e_total_kw": "$E_{\\mathrm{total}}$",
    "make_up_h2_kmol_h": "$H_{\\mathrm{mu}}$",
    "hydrogen_loss_kmol_h": "$H_{\\mathrm{loss}}$",
}
OUTPUT_UNITS = {
    "product_sulfur_ppm": "ppmw", "product_nitrogen_ppm": "ppmw", "product_olefin_vol_pct": "vol%",
    "ron_loss": "", "e_total_kw": "kW",  # Delta RON is dimensionless
    "make_up_h2_kmol_h": "kmol/h", "hydrogen_loss_kmol_h": "kmol/h",
}
# Display scale and unit: kW shown in MW, olefins in vol%; tables keep native units.
DISPLAY_UNITS = {
    "product_sulfur_ppm": (1.0, "ppmw"), "product_nitrogen_ppm": (1.0, "ppmw"),
    "product_olefin_vol_pct": (1.0, "vol%"), "ron_loss": (1.0, ""), "e_total_kw": (1e-3, "MW"),
    "make_up_h2_kmol_h": (1.0, "kmol/h"), "hydrogen_loss_kmol_h": (1.0, "kmol/h"),
}
VARIABLE_SYMBOLS = {
    "coker_percent": "$w_{\\mathrm{coker}}$", "inlet_temp_c": "$T_{\\mathrm{in}}$", "reactor_pressure_kpa": "$P$",
    "h2_flow_kgmole_h": "$F_{\\mathrm{H2}}$", "recycle_h2_purity_tee": "$y_{\\mathrm{H2}}$", **OUTPUT_SYMBOLS,
}
NETWORK_LABELS = {"ReLU": "ReLU (MILP)"}
SHAP_CMAP = mpl.colors.LinearSegmentedColormap.from_list("shap_blue_red", ["#008BFB", "#FF0051"])


def _panel_tag(ax: plt.Axes, tag: str, label: str) -> None:
    """Panel letter and title above the axes; a figure with a single panel has neither."""
    if tag:
        ax.text(0.0, 1.04, f"({tag}) {label}", transform=ax.transAxes, ha="left", va="bottom")


def _panel_letters(n: int) -> str | list[str]:
    return "abcdefgh" if n > 1 else [""]


# The holdout runs test the network, so they carry the accent; the development runs are context.
PARITY_DEV_STYLE = {"facecolors": "none", "edgecolors": MUTED_LIGHT, "linewidths": 0.4, "s": 6}
PARITY_TEST_STYLE = {"facecolors": "none", "edgecolors": BLUE, "linewidths": 0.4, "s": 7, "marker": "^"}


def draw_parity_grid(panels: dict[str, dict[str, Any]], *, width_mm: float = 144.0) -> plt.Figure:
    """Observed against predicted (unclipped) with y = x for every output in one figure, four panels per row; the last
    slot of the grid holds the legend. Residual strips are left out at this size; the metrics are in a table.
    """
    width_in = width_mm / 25.4
    n_col, rows = 4, (len(panels) + 1 + 3) // 4
    fig = plt.figure(figsize=(width_in, (0.06 + 0.28 * rows) * width_in))
    size_w, size_h = 0.175, 0.175 / (0.06 + 0.28 * rows)
    row_h = (1.0 - 0.10) / rows
    for k, p in enumerate(panels.values()):
        x0 = 0.075 + (k % n_col) * 0.24
        y0 = 1.0 - row_h * (k // n_col + 1) + 0.035
        ax = fig.add_axes([x0, y0, size_w, size_h])
        lo = min(p["obs_dev"].min(), p["obs_test"].min(), p["pred_dev"].min(), p["pred_test"].min())
        hi = max(p["obs_dev"].max(), p["obs_test"].max(), p["pred_dev"].max(), p["pred_test"].max())
        pad = 0.04 * (hi - lo)
        ax.scatter(p["obs_dev"], p["pred_dev"], label="Development", **PARITY_DEV_STYLE)
        ax.scatter(p["obs_test"], p["pred_test"], label="Holdout", **PARITY_TEST_STYLE)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=BLACK, linestyle="--", linewidth=0.8)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f"{p['symbol']}" + (f" ({p['unit']})" if p["unit"] else ""), pad=3)
        _style_axis(ax, 3)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(mpl.ticker.ScalarFormatter(useOffset=False))
    fig.text(0.5, 0.01, "Observed (HYSYS)", ha="center", va="bottom")
    fig.text(0.005, 0.5, "Predicted (network)", ha="left", va="center", rotation=90)
    key = fig.add_axes([0.075 + (len(panels) % n_col) * 0.24, 1.0 - row_h * (len(panels) // n_col + 1) + 0.035,
                        size_w, size_h])
    key.axis("off")
    key.legend(*fig.axes[0].get_legend_handles_labels(), loc="center", frameon=False, markerscale=2.0)
    return fig


def _swarm_offsets(x: np.ndarray, half_height: float = 0.4, n_bins: int = 100) -> np.ndarray:
    """Vertical offsets that stack points of similar x (beeswarm layout)."""
    span = float(np.ptp(x)) or 1.0
    bins = np.round(n_bins * (x - x.min()) / span).astype(int)
    order = np.lexsort((x, bins))
    offsets, layer, last = np.zeros(len(x)), 0, -1
    for i in order:
        layer = 0 if bins[i] != last else layer + 1
        offsets[i] = np.ceil(layer / 2) * (1 if layer % 2 else -1)
        last = bins[i]
    peak = np.abs(offsets).max()
    return offsets * (half_height / peak) if peak > 0 else offsets


def draw_shap_beeswarm(panels: dict[str, dict[str, Any]], feature_labels: list[str], *,
                       width_mm: float = 144.0) -> plt.Figure:
    """One row per input ordered by mean |phi| within the panel; colour is the input value (5th-95th
    percentile). Several panels sit two per row; each panel carries its "x_label".
    """
    width_in = width_mm / 25.4
    rows = (len(panels) + 1) // 2
    fig = plt.figure(figsize=(width_in, 0.45 * width_in if len(panels) == 1 else 0.30 * rows * width_in))
    norm = mpl.colors.Normalize(0.0, 1.0)
    h = 1.0 / rows
    for k, (tag, (label, p)) in enumerate(zip(_panel_letters(len(panels)), panels.items())):
        order = np.argsort(np.mean(np.abs(p["phi"]), axis=0))
        if len(panels) == 1:
            ax = fig.add_axes([0.20, 0.17, 0.70, 0.73])
        else:
            ax = fig.add_axes([0.17 + 0.44 * (k % 2), 1.0 - h * (k // 2 + 1) + 0.24 * h, 0.26, 0.62 * h])
        for row, j in enumerate(order):
            v = p["values"][:, j]
            lo, hi = np.percentile(v, [5, 95])
            colour = np.clip((v - lo) / (hi - lo if hi > lo else 1.0), 0.0, 1.0)
            ax.scatter(p["phi"][:, j], row + _swarm_offsets(p["phi"][:, j]), c=colour, cmap=SHAP_CMAP, norm=norm,
                       s=2.0, linewidths=0)
        ax.axvline(0.0, color="#7F7F7F", linewidth=0.6, zorder=0)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([feature_labels[j] for j in order])
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlabel(p["x_label"])
        ax.tick_params(direction="in", length=2.5, width=0.6)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        _panel_tag(ax, tag, label)
    cax = fig.add_axes([0.925, 0.17, 0.014, 0.73])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=SHAP_CMAP), cax=cax)
    _style_colorbar(bar, "Input value", [0.0, 1.0])
    bar.set_ticklabels(["Low", "High"])
    bar.ax.yaxis.set_label_position("left")  # on the right it falls outside the figure, beside the tick labels
    return fig


# Retained checkpoint: vermilion circle with a black edge, the same in both panels.
RETAINED_STYLE = {"marker": "o", "markersize": 4, "markerfacecolor": VERMILION,
                                                       "markeredgecolor": BLACK, "markeredgewidth": 0.6,
                                                       "linestyle": "none"}


def draw_learning_curves(history: dict[str, Any], *, width_mm: float = 144.0) -> plt.Figure:
    """The deployed ReLU network, MSE per epoch on the training rows (grey) and the early-stopping rows
    (blue), the retained checkpoint marked.
    """
    width_in = width_mm / 25.4
    fig = plt.figure(figsize=(width_in, 0.44 * width_in))
    ax = fig.add_axes([0.10, 0.15, 0.87, 0.72])
    epochs = np.arange(1, len(history["train"]) + 1)
    # Light grey against blue, so the two curves differ in greyscale as well.
    ax.plot(epochs, history["train"], color=TRAIN_GREY, linewidth=0.5, zorder=1)
    ax.plot(epochs, history["val"], color=BLUE, linewidth=0.5, zorder=2)
    best = int(history["best_epoch"])
    best_val = float(history["val"][best - 1])
    ax.plot(best, best_val, zorder=3, **RETAINED_STYLE)
    ax.set_yscale("log")
    # A small left margin keeps the epoch-1 loss clear of the axis line.
    ax.set_xlim(-0.015 * len(epochs), len(epochs))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (standardised outputs)")
    ax.tick_params(which="both", direction="in", width=0.6, top=True, right=True)
    ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(1000))
    ax.xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
    # Legend in one row above the frame, clear of the data.
    ax.legend(handles=[mpl.lines.Line2D([], [], color=TRAIN_GREY, linewidth=0.8, label="Training rows"),
                       mpl.lines.Line2D([], [], color=BLUE, linewidth=0.8, label="Early-stopping rows"),
                       mpl.lines.Line2D([], [], label=f"Retained network (epoch {best:,})", **RETAINED_STYLE)],
              loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, handlelength=1.5,
              columnspacing=1.6, borderaxespad=0.0)
    return fig


def draw_hpo_selection(table: pd.DataFrame, *, width_mm: float = 144.0) -> plt.Figure:
    """CV error of every configuration, grouped by network size, in a fixed lr/wd order, marker = learning
    rate, bars = 1 SE, dashed = 1-SE threshold.
    """
    width_in = width_mm / 25.4
    fig, ax = plt.subplots(figsize=(width_in, 0.45 * width_in))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.17, top=0.86)
    sizes = table[["width", "depth"]].drop_duplicates().sort_values(["depth", "width"]).to_numpy()
    lrs, wds = sorted(table.lr.unique()), sorted(table.wd.unique())
    # Three grid values plus up to four grid extensions (CrossValidationHPO, max_extensions = 4).
    markers = dict(zip(lrs, ("s", "o", "^", "D", "v", "<", ">")))
    n_cfg = len(lrs) * len(wds)
    offsets = np.linspace(-0.36, 0.36, n_cfg)
    for k, (w, d) in enumerate(sizes):
        sub = table[(table.width == w) & (table.depth == d)].sort_values(["lr", "wd"])
        for pos, row in zip(offsets, sub.itertuples()):
            chosen = bool(row.selected)
            ax.errorbar(k + pos, row.macro_nrmse_mean, yerr=row.macro_nrmse_se, fmt=markers[row.lr], markersize=3.5,
                        color=VERMILION if chosen else BLUE, markerfacecolor=VERMILION if chosen else "none",
                        markeredgecolor=BLACK if chosen else BLUE, elinewidth=0.5, capsize=1.0,
                        markeredgewidth=0.6, zorder=3 if chosen else 2)
    best = table.sort_values("macro_nrmse_mean").iloc[0]
    ax.axhline(best.macro_nrmse_mean + best.macro_nrmse_se, color=BLACK, linestyle="--", linewidth=0.8, zorder=1)
    for k in range(1, len(sizes)):
        ax.axvline(k - 0.5, color="#D9D9D9", linewidth=0.6, zorder=0)
    ax.set_xticks(range(len(sizes)))
    ax.set_xlim(-0.5, len(sizes) - 0.5)
    ax.set_ylim(0.0, None)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.01))
    ax.set_xticklabels([f"[{', '.join([str(int(w))] * int(d))}]" for w, d in sizes])
    ax.set_xlabel("Hidden layers")
    ax.set_ylabel("CV macro-NRMSE")
    ax.tick_params(direction="in", width=0.6)
    ax.tick_params(axis="x", length=0)
    handles = [mpl.lines.Line2D([], [], marker=markers[lr], markersize=3.5, color=BLUE, markerfacecolor="none",
                                linestyle="none", label=rf"$\eta = 10^{{{np.log10(lr):.0f}}}$") for lr in lrs]
    handles += [
        mpl.lines.Line2D([], [], marker="o", markersize=3.5, color=VERMILION, markeredgecolor=BLACK, linestyle="none",
                         label="Selected"),
        mpl.lines.Line2D([], [], color=BLACK, linestyle="--", linewidth=0.8, label="1-SE threshold"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=5, frameon=False,
               handlelength=1.5, columnspacing=1.0, handletextpad=0.3)
    return fig   # the weight-decay order inside each learning rate is in the caption, not on the artwork


def _draw_network(
    ax: plt.Axes,
    hidden_layers: dict[str, list[int]],
    input_labels: list[str],
    output_labels: list[str],
    max_drawn: int = 6,
) -> None:
    """Layer diagram: inputs, hidden layers, outputs; a layer wider than max_drawn is drawn with max_drawn nodes and an
    ellipsis.
    """
    n_hidden = len(next(iter(hidden_layers.values())))
    ax.set_xlim(-3.2, 3 * (n_hidden + 1) + 3.4)
    ax.set_ylim(-4.4, 5.9)
    ax.set_aspect("equal")
    ax.axis("off")

    def column(n: int, drawn: int) -> list[float | None]:
        if n <= drawn:
            return list(np.linspace((n - 1) / 2, -(n - 1) / 2, n))
        half = drawn // 2
        return [*np.linspace(3.5, 3.5 - (half - 1), half), None, *np.linspace(-3.5 + (half - 1), -3.5, half)]

    layers = [column(len(input_labels), len(input_labels))]
    layers += [column(max(v[i] for v in hidden_layers.values()), max_drawn) for i in range(n_hidden)]
    layers.append(column(len(output_labels), len(output_labels)))
    xs = [3.0 * i for i in range(len(layers))]
    for (xa, ya), (xb, yb) in zip(zip(xs, layers), zip(xs[1:], layers[1:])):
        for y1 in (y for y in ya if y is not None):
            for y2 in (y for y in yb if y is not None):
                ax.plot([xa, xb], [y1, y2], color="#8C8C8C", linewidth=0.4, zorder=1)
    colours = [BLUE] + ["#E69F00"] * n_hidden + [VERMILION]
    for i, (x, ys) in enumerate(zip(xs, layers)):
        for y in ys:
            if y is None:  # vertical ellipsis drawn as three dots (the serif font has no U+22EE glyph)
                ax.plot([x, x, x], [-0.45, 0.0, 0.45], linestyle="none", marker="o", markersize=1.8, color=BLACK)
                continue
            ax.add_patch(Circle((x, y), 0.36, facecolor=colours[i], edgecolor=BLACK, linewidth=0.6, zorder=2))
    headers = [f"Input\n($n$ = {len(input_labels)})"]
    headers += [f"Hidden {i + 1}\n" + "\n".join(f"{a}: {v[i]}" for a, v in hidden_layers.items()) for i in range(n_hidden)]
    headers.append(f"Output\n($n$ = {len(output_labels)})")
    for x, text in zip(xs, headers):
        ax.text(x, 4.4, text, ha="center", va="bottom")
    for y, text in zip(layers[0], input_labels):
        ax.text(xs[0] - 0.55, y, text, ha="right", va="center")
    for y, text in zip(layers[-1], output_labels):
        ax.text(xs[-1] + 0.55, y, text, ha="left", va="center")


def draw_relu_structure(hidden_layers: dict[str, list[int]], input_labels: list[str], output_labels: list[str], *,
                        width_mm: float = 144.0) -> plt.Figure:
    """Diagram of the deployed ReLU network."""
    width_in = width_mm / 25.4
    fig = plt.figure(figsize=(width_in, 0.60 * width_in))
    _draw_network(fig.add_axes([0.0, 0.0, 1.0, 1.0]), hidden_layers, input_labels, output_labels)
    return fig


# Optimisation figures: the formulation is coded by colour and line style, so the two are told apart in colour, in
# greyscale and where the lines overlap (Cambridge Journals Artwork Guide). Near-black against a mid blue keeps the
# contrast in greyscale; markers are kept for points that need one (relaxed limits, end points, single points).
FORMULATION_STYLE = {"MICL": "-", "C-MICL": "--"}
FORMULATION_COLOURS = {"MICL": "#1A1A1A", "C-MICL": "#3A6EA5"}
FORMULATION_MARKERS = {"MICL": "o", "C-MICL": "s"}
LIMIT_COLOUR = "#4D4D4D"


def _sweep_legend(fig: plt.Figure, extra: list[Any] | None = None, ncol: int = 3) -> None:
    """Formulation (colour, marker, line style), then extra. There is one surrogate, so it has no legend entry."""
    handles = [mpl.lines.Line2D([], [], color=FORMULATION_COLOURS[f], linewidth=1.0, linestyle=ls, label=f)
               for f, ls in FORMULATION_STYLE.items()]
    fig.legend(handles=handles + (extra or []), loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=ncol, frameon=False, handlelength=2.0, columnspacing=1.0)


LEVEL_SHADE = {"facecolor": "#E7E7E7", "edgecolor": "none", "linewidth": 0}


def _shade_levels(ax: plt.Axes, optima: pd.DataFrame) -> bool:
    """Shade in grey every blend level where no formulation meets the specifications (its points are goal-programme
    points). Each level is shaded on its own, so a level where one formulation succeeds is never covered. Returns
    whether any level was shaded.
    """
    met_levels = set(optima.loc[optima.specs_met.astype(bool), "coker_percent"].astype(float))
    shaded = False
    for w in sorted(set(optima.coker_percent.astype(float)) - met_levels):
        ax.axvspan(w - 0.5, w + 0.5, zorder=0, **LEVEL_SHADE)
        shaded = True
    return shaded


def _shade_legend(grey: bool, relaxed: bool) -> list[Any]:
    """Legend entries only for what the figure shows."""
    out = []
    if relaxed:
        out.append(mpl.lines.Line2D([], [], color=BLACK, linestyle="none", marker="o", markersize=3.0,
                                    markerfacecolor="white", markeredgewidth=0.6, label="Limits relaxed"))
    if grey:
        out.append(mpl.patches.Patch(label="Limits not met", **LEVEL_SHADE))
    return out


def _relaxed(optima: pd.DataFrame) -> bool:
    return bool((~optima.specs_met.astype(bool)).any())


def _sweep_lines(ax: plt.Axes, optima: pd.DataFrame, column: str, factor: float = 1.0) -> None:
    """One line per (network, formulation); unsolved levels stay as gaps."""
    for (_net, form), grp in optima.groupby(["network", "formulation"]):
        g = grp.sort_values("coker_percent")
        ok = g["status"].eq("optimal")
        ax.plot(g["coker_percent"], np.where(ok, factor * g[column], np.nan), color=FORMULATION_COLOURS[form],
                linestyle=FORMULATION_STYLE[form], linewidth=1.0, zorder=3)
        # Goal-programme points of this formulation (specifications not met) are drawn open.
        miss = ok & ~g.specs_met.astype(bool)
        ax.plot(g.loc[miss, "coker_percent"], factor * g.loc[miss, column], linestyle="none",
                marker=FORMULATION_MARKERS[form], markersize=3.0, markerfacecolor="white",
                markeredgecolor=FORMULATION_COLOURS[form], markeredgewidth=0.6, zorder=4)


def _limit_line(ax: plt.Axes, value: float, label: str = "", below: bool = False) -> None:
    """A limit as a thin dashed line under the data, optionally labelled at the right end of the panel, above the
    line or, where the frame leaves no room above it, below.
    """
    ax.axhline(value, color=LIMIT_COLOUR, linewidth=0.6, linestyle=(0, (4, 2)), zorder=1)
    if label:
        ax.text(0.98, value, label, transform=ax.get_yaxis_transform(), ha="right", va="top" if below else "bottom",
                color=LIMIT_COLOUR)


def _blend_axes(fig: plt.Figure, n: int, top: float = 0.92, per_row: int = 2, bottom: float = 0.08) -> list[plt.Axes]:
    """`per_row` panels per row (two or three); each row gets an equal share of the figure height."""
    rows = -(-n // per_row)
    slot = (top - bottom) / rows
    left, step, width = (0.10, 0.49, 0.38) if per_row == 2 else (0.09, 0.325, 0.235)
    axes: list[plt.Axes] = []
    for k in range(n):
        ax = fig.add_axes([left + step * (k % per_row), bottom + slot * (rows - 1 - k // per_row), width, 0.714 * slot],
                          sharex=axes[0] if axes else None)
        ax.set_xlim(4.5, 35.5)
        axes.append(ax)
    return axes


def draw_optimal_operation(
    optima: pd.DataFrame, flow_bounds: pd.DataFrame, *, width_mm: float = 144.0,
    pressure_bounds: tuple[float, float] | None = None, t_out_limit: float | None = None,
) -> plt.Figure:
    """Least E_real (the coker-energy front: one point per blend), the optimal T, P, F and recycle purity, and the
    reactor outlet temperature against the blend; dotted lines in (d) are the sampled flow range, the line in (f) the
    recombination limit. The catalyst cycle is not drawn: it sits on its floor at every optimum.
    """
    width_in = width_mm / 25.4
    panels = [("e_real_kw", 1e-3, r"$E_{\mathrm{real}}$ (MW)"), ("inlet_temp_c", 1.0, r"$T_{\mathrm{in}}$ (°C)"),
              ("reactor_pressure_kpa", 1.0, r"$P$ (kPa)"), ("h2_flow_kgmole_h", 1.0, r"$F_{\mathrm{H2}}$ (kmol/h)"),
              ("recycle_h2_purity_tee", 1.0, r"$y_{\mathrm{H2}}$ (mol/mol)"),
              ("reactor_outlet_temp_c", 1.0, r"$T_{\mathrm{out}}$ (°C)")]
    # Three panels per row keep the figure to about half a page.
    fig = plt.figure(figsize=(width_in, 0.62 * width_in))
    grey = False
    for k, (ax, tag, (col, factor, label)) in enumerate(zip(_blend_axes(fig, len(panels), top=0.98, per_row=3, bottom=0.12), "abcdef",
                                                          panels)):
        grey = _shade_levels(ax, optima) or grey
        _sweep_lines(ax, optima, col, factor)
        if col == "h2_flow_kgmole_h":
            for edge in ("f_low", "f_high"):
                ax.plot(flow_bounds["coker_percent"], flow_bounds[edge], color=LIMIT_COLOUR, linestyle=(0, (1, 1)),
                        linewidth=0.6)
        # The pressure axis spans the whole decision range, so a change of the optimal pressure is shown at its size.
        if col == "reactor_pressure_kpa" and pressure_bounds is not None:
            pad = 0.04 * (pressure_bounds[1] - pressure_bounds[0])
            ax.set_ylim(pressure_bounds[0] - pad, pressure_bounds[1] + pad)
        if col == "reactor_outlet_temp_c" and t_out_limit is not None:
            _limit_line(ax, t_out_limit, f"limit {t_out_limit:g} °C", below=True)
            # The gap to the limit is the cycle headroom, so the axis reaches above the limit.
            ax.set_ylim(None, t_out_limit + 4.0)
        ax.set_ylabel(label)
        ax.set_xlabel(r"$w_{\mathrm{coker}}$ (vol%)" if k >= len(panels) - 3 else "")
        ax.tick_params(labelbottom=k >= len(panels) - 3)
        _style_axis(ax)
        ax.text(0.0, 1.03, f"({tag})", transform=ax.transAxes, ha="left", va="bottom")
    # The axis ends half a level past the last blend with a point; the caption states that none exists beyond it.
    fig.axes[0].set_xlim(4.5, float(optima.coker_percent.max()) + 0.5)
    _sweep_legend(fig, _shade_legend(grey, _relaxed(optima)), ncol=4)
    return fig


def draw_optimal_specifications(
    optima: pd.DataFrame, limits: Mapping[str, float], *, width_mm: float = 144.0,
) -> plt.Figure:
    """S, N, RON loss and make-up hydrogen at the optimum; limits as labelled lines and, for C-MICL, the constrained
    upper value h + q u (dotted). RON loss has no limit.
    """
    width_in = width_mm / 25.4
    fig = plt.figure(figsize=(width_in, 0.84 * width_in))
    cols = [("product_sulfur_ppm", r"$S_{\mathrm{prod}}$ (ppmw)"), ("product_nitrogen_ppm", r"$N_{\mathrm{prod}}$ (ppmw)"),
            ("ron_loss", r"$\Delta\mathrm{RON}$"), ("make_up_h2_kmol_h", r"$H_{\mathrm{mu}}$ (kmol/h)")]
    grey = bound = False
    for k, (ax, tag, (col, label)) in enumerate(zip(_blend_axes(fig, 4), "abcd", cols)):
        grey = _shade_levels(ax, optima) or grey
        _sweep_lines(ax, optima, col)
        if col in limits:
            if f"upper_{col}" in optima.columns:
                cm = optima[optima.formulation == "C-MICL"]
                for _net, grp in cm.groupby("network"):
                    gr = grp.sort_values("coker_percent")
                    ok = gr["status"].eq("optimal")
                    ax.plot(gr["coker_percent"], np.where(ok, gr[f"upper_{col}"], np.nan),
                            color=FORMULATION_COLOURS["C-MICL"], linestyle=(0, (1, 1)), linewidth=0.8, zorder=3)
                    bound = True
            _limit_line(ax, limits[col], "limit")
        ax.set_ylabel(label)
        ax.set_xlabel(r"$w_{\mathrm{coker}}$ (vol%)" if k >= 2 else "")
        ax.tick_params(labelbottom=k >= 2)
        _style_axis(ax, 4)
        ax.text(0.0, 1.03, f"({tag})", transform=ax.transAxes, ha="left", va="bottom")
    # As in Figure 4, the axis ends half a level past the last blend with a point; the caption states that none exists
    # beyond it.
    fig.axes[0].set_xlim(4.5, float(optima.coker_percent.max()) + 0.5)
    extra = []
    if bound:
        extra.append(mpl.lines.Line2D([], [], color=FORMULATION_COLOURS["C-MICL"], linestyle=(0, (1, 1)), linewidth=0.8,
                                      label="C-MICL upper value"))
    _sweep_legend(fig, extra + _shade_legend(grey, _relaxed(optima)), ncol=5)
    return fig


def draw_conformal_coverage(coverage: pd.DataFrame, target: float, *, width_mm: float = 144.0) -> plt.Figure:
    """Coverage on the holdout test half per constrained output, 95 % Clopper-Pearson intervals,
    target 1 - alpha_k.
    """
    width_in = width_mm / 25.4
    fig, ax = plt.subplots(figsize=(width_in, 0.40 * width_in))
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.14, top=0.84)
    outputs = list(dict.fromkeys(coverage["output"]))
    g = coverage.set_index("output").loc[outputs]
    ax.errorbar(np.arange(len(outputs)), g["coverage"], yerr=[g["coverage"] - g["ci_low"], g["ci_high"] - g["coverage"]],
                fmt="o", markersize=4, color=BLUE, elinewidth=0.8, capsize=2)
    ax.axhline(target, color=BLACK, linestyle="--", linewidth=0.8)
    ax.set_xticks(range(len(outputs)))
    ax.set_xticklabels([OUTPUT_SYMBOLS[o] for o in outputs])
    ax.set_xlim(-0.5, len(outputs) - 0.5)
    ax.set_ylabel("Coverage, holdout test half")
    ax.set_ylim(min(0.9, float(coverage["ci_low"].min()) - 0.01), 1.005)
    ax.tick_params(direction="in", length=2.5, width=0.6)
    fig.legend(handles=[mpl.lines.Line2D([], [], color=BLACK, linestyle="--", linewidth=0.8,
                                         label=r"Target $1-\alpha_k$")],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    return fig


def draw_energy_before_after(runs: pd.DataFrame, optima: pd.DataFrame, *, width_mm: float = 144.0) -> plt.Figure:
    """Energy before and after optimisation, at the blends where HYSYS runs meet every limit and the cycle
    floor. (a) the runs of each blend as a box (median, quartiles, whiskers to the extremes) with the least-energy
    optimum of each formulation beside it; (b) the saving of each optimum against the median run, as a lollipop.
    """
    width_in = width_mm / 25.4
    fig = plt.figure(figsize=(width_in, 0.42 * width_in))
    ax = fig.add_axes([0.085, 0.16, 0.50, 0.66])
    ax2 = fig.add_axes([0.70, 0.16, 0.285, 0.66])
    levels = sorted(runs.coker_percent.unique())
    groups = [1e-3 * runs.loc[runs.coker_percent == w, "e_real_kw"].to_numpy() for w in levels]
    ax.boxplot(groups, positions=levels, widths=0.45, whis=(0, 100), patch_artist=True, showfliers=False,
               boxprops={"facecolor": "#E6E6E6", "edgecolor": "#4D4D4D", "linewidth": 0.6},
               medianprops={"color": BLACK, "linewidth": 1.0}, whiskerprops={"color": "#4D4D4D", "linewidth": 0.6},
               capprops={"color": "#4D4D4D", "linewidth": 0.6}, zorder=2)
    median = pd.Series([float(np.median(g)) for g in groups], index=levels)
    best = pd.Series([float(np.min(g)) for g in groups], index=levels)
    forms = [f for f in FORMULATION_STYLE if f in set(optima.formulation)]
    shift = {f: 0.24 * (k - (len(forms) - 1) / 2) for k, f in enumerate(forms)}
    for form in forms:
        g = optima[(optima.formulation == form) & optima.specs_met.astype(bool)].set_index("coker_percent")
        common = [w for w in levels if w in g.index]
        e = 1e-3 * g.loc[common, "e_real_kw"]
        ax.plot(np.array(common) + 0.42 + shift[form], e, linestyle="none", markersize=4.0, zorder=4,
                color=FORMULATION_COLOURS[form], marker=FORMULATION_MARKERS[form])
    # (b) the MICL saving against two baselines: the median run (accent) and the best run of the blend (grey).
    g = optima[(optima.formulation == "MICL") & optima.specs_met.astype(bool)].set_index("coker_percent")
    common = [w for w in levels if w in g.index]
    e = 1e-3 * g.loc[common, "e_real_kw"].to_numpy()
    # Different markers as well as colours, so the two baselines separate in greyscale.
    for base, colour, marker, name in ((median, BLUE, "o", "median run"), (best, MUTED, "D", "best run")):
        saving = 100.0 * (base.loc[common].to_numpy() - e) / base.loc[common].to_numpy()
        ax2.plot(common, saving, color=colour, linewidth=1.0, marker=marker, markersize=3.0)
        # Labels sit at the left end, below each line, where neither line passes.
        ax2.text(common[0], saving[0] - 1.2 if name == "median run" else 0.4, f"vs {name}", ha="left", va="top"
                 if name == "median run" else "bottom")
    ax.set_ylabel(r"$E_{\mathrm{real}}$ (MW)")
    ax2.set_ylabel("MICL saving (%)")
    ax2.set_ylim(0.0, None)
    for a, tag in ((ax, "a"), (ax2, "b")):
        a.set_xlabel(r"$w_{\mathrm{coker}}$ (vol%)")
        a.set_xticks(levels[::2])
        a.set_xticklabels([f"{w:g}" for w in levels[::2]])
        a.tick_params(direction="in", length=2.5, width=0.6)
        a.yaxis.set_major_locator(MaxNLocator(5))
        a.text(0.0, 1.03, f"({tag})", transform=a.transAxes, ha="left", va="bottom")
    ax.set_xlim(levels[0] - 0.7, levels[-1] + 0.9)
    ax2.set_xlim(levels[0] - 0.5, levels[-1] + 0.5)
    handles = [mpl.patches.Patch(facecolor="#E6E6E6", edgecolor="#4D4D4D", linewidth=0.6,
                                 label="HYSYS runs meeting every limit")]
    handles += [mpl.lines.Line2D([], [], color=FORMULATION_COLOURS[f], marker=FORMULATION_MARKERS[f], linestyle="none",
                                 markersize=4.0, label=f"{f} optimum") for f in forms]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
               handlelength=1.5, columnspacing=1.2)
    return fig


def draw_coker_energy_front(optima: pd.DataFrame, min_cycle_years: float, *, width_mm: float = 144.0,
                            longest: pd.DataFrame | None = None) -> plt.Figure:
    """The Pareto front of the study. (a) least E_real against the coker share with every limit and the cycle
    floor met; the axis ends one level past the front. (b) why it ends: the longest cycle attainable at each blend
    with every specification met (max_life case) against the shortest accepted cycle; the blend where it crosses is
    the end of the front.
    """
    width_in = width_mm / 25.4
    fig = plt.figure(figsize=(width_in, 0.42 * width_in))
    ax = fig.add_axes([0.085, 0.16, 0.39, 0.68])
    ax2 = fig.add_axes([0.595, 0.16, 0.39, 0.68])
    forms = [f for f in FORMULATION_STYLE if f in set(optima.formulation)]
    fronts = {f: optima[(optima.formulation == f) & optima.specs_met.astype(bool)].sort_values("coker_percent")
              for f in forms}
    end = max(float(g.coker_percent.max()) for g in fronts.values())
    for form, g in fronts.items():
        ax.plot(g.coker_percent, 1e-3 * g.e_real_kw, color=FORMULATION_COLOURS[form], linestyle=FORMULATION_STYLE[form],
                linewidth=1.0, zorder=3)
        # The end point of each front is the result, so it alone carries a marker.
        ax.plot(g.coker_percent.iloc[-1], 1e-3 * g.e_real_kw.iloc[-1], marker=FORMULATION_MARKERS[form], markersize=3.5,
                color=FORMULATION_COLOURS[form], linestyle="none", zorder=4)
    last = fronts[forms[0]].iloc[-1]
    ax.annotate(f"{last.coker_percent:g} vol%, {1e-3 * last.e_real_kw:.1f} MW",
                (last.coker_percent, 1e-3 * last.e_real_kw), xytext=(-6, 0), textcoords="offset points",
                ha="right", va="center")
    ax.set_xlim(4.0, end + 1.0)
    ax.set_ylabel(r"Least $E_{\mathrm{real}}$ (MW)")
    if longest is not None:
        _limit_line(ax2, min_cycle_years)
        for form in forms:
            lg = longest[(longest.formulation == form) & (longest.status == "optimal")].sort_values("coker_percent")
            ax2.plot(lg.coker_percent, lg.catalyst_life_years, color=FORMULATION_COLOURS[form],
                     linestyle=FORMULATION_STYLE[form], linewidth=1.0, zorder=3)
            # The last blend whose longest cycle still reaches the minimum ends the front of panel (a).
            end_row = lg[lg.catalyst_life_years >= min_cycle_years].iloc[-1]
            ax2.plot(end_row.coker_percent, end_row.catalyst_life_years, marker=FORMULATION_MARKERS[form],
                     markersize=3.5, color=FORMULATION_COLOURS[form], linestyle="none", zorder=4)
            # MICL ends at the higher blend: its label goes up and right, the C-MICL label down and left.
            micl = form == "MICL"
            ax2.annotate(f"{end_row.coker_percent:g} vol%", (end_row.coker_percent, end_row.catalyst_life_years),
                         xytext=(5, 7) if micl else (-5, -8), textcoords="offset points",
                         ha="left" if micl else "right", va="center", color=FORMULATION_COLOURS[form])
        ax2.set_ylim(0.0, 1.1 * float(longest.catalyst_life_years.max()))
    ax2.set_ylabel("Longest attainable cycle (years)")
    for a, tag in ((ax, "a"), (ax2, "b")):
        a.set_xlabel(r"$w_{\mathrm{coker}}$ (vol%)")
        _style_axis(a, 5)
        a.text(0.0, 1.03, f"({tag})", transform=a.transAxes, ha="left", va="bottom")
    handles = [mpl.lines.Line2D([], [], color=FORMULATION_COLOURS[f], linestyle=FORMULATION_STYLE[f],
                                marker=FORMULATION_MARKERS[f], markersize=3.0, linewidth=1.0, label=f) for f in forms]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
               handlelength=2.0, columnspacing=1.5)
    return fig


def draw_hysys_validation(
    validation: pd.DataFrame, limits: Mapping[str, float], *, width_mm: float = 144.0,
) -> plt.Figure:
    """Surrogate prediction at each optimum against the HYSYS re-simulation (columns <col> and hysys_<col>),
    limits as black lines. The surrogate is drawn in BLUE, the formulation by marker.
    """
    width_in = width_mm / 25.4
    fig = plt.figure(figsize=(width_in, 0.42 * width_in))
    cols = [("product_sulfur_ppm", 1.0, "ppmw"), ("product_nitrogen_ppm", 1.0, "ppmw"), ("e_real_kw", 1e-3, "MW")]
    markers = {"MICL": "o", "C-MICL": "^"}
    for k, (tag, (col, factor, unit)) in enumerate(zip("abc", cols)):
        ax = fig.add_axes([0.10 + 0.33 * k, 0.19, 0.23, 0.64])
        for form, g in validation.groupby("formulation"):
            ax.scatter(factor * g[f"hysys_{col}"], factor * g[col], s=8, marker=markers[form], facecolors="none",
                       edgecolors=BLUE, linewidths=0.6)
        lo = factor * min(validation[col].min(), validation[f"hysys_{col}"].min())
        hi = factor * max(validation[col].max(), validation[f"hysys_{col}"].max())
        ax.plot([lo, hi], [lo, hi], color="0.6", linewidth=0.6, zorder=0)
        if col in limits:
            ax.axvline(limits[col], color=BLACK, linewidth=0.8)
        symbol = OUTPUT_SYMBOLS.get(col, r"$E_{\mathrm{real}}$")
        ax.set_xlabel(f"HYSYS {symbol} ({unit})")
        ax.set_ylabel(f"Surrogate {symbol} ({unit})")
        _style_axis(ax, 4)
        ax.text(0.0, 1.03, f"({tag})", transform=ax.transAxes, ha="left", va="bottom")
    handles = [mpl.lines.Line2D([], [], marker=mk, linestyle="none", markerfacecolor="none", color=BLUE, label=f)
               for f, mk in markers.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    return fig


# Design axes with units, for the Shapley figures.
DESIGN_AXIS_UNIT_LABELS = {
    "coker_percent": "$w_{\\mathrm{coker}}$ (vol%)",
    "h2_hc_ratio": "H$_2$/HC (Sm$^3$/m$^3$)",
    "inlet_temp_c": "$T_{\\mathrm{in}}$ (°C)",
    "reactor_pressure_kpa": "$P$ (kPa)",
    "recycle_h2_purity_tee": "$y_{\\mathrm{H2}}$ (mol/mol)",
}
LEVEL_MARKERS = {
    "I": {"marker": "o", "fill": True}, "II": {"marker": "o", "fill": False}, "III": {"marker": "x", "fill": True},
}


def draw_extrapolation_tradeoff(
    sweep: pd.DataFrame, hysys: pd.DataFrame | None = None, *, width_mm: float = 144.0,
) -> plt.Figure:
    """Least E_real against the hull offset delta, one panel per coker level.

    Colour and line style give the formulation, the marker the extrapolation level (filled I, open II, cross III).
    Each blend has its own energy scale. hysys adds a row with surrogate minus HYSYS E_total at the same points.
    """
    width_in = width_mm / 25.4
    levels = sorted(sweep["coker_percent"].unique())
    rows = 2 if hysys is not None and not hysys.empty else 1
    base_in = (0.16 + 0.28 * rows) * width_in
    extra_in = 0.30  # above the panels, for the two-row legend, so it clears the panel labels
    fig = plt.figure(figsize=(width_in, base_in + extra_in))
    scale = base_in / (base_in + extra_in)
    row_h = 0.78 / rows
    panel_w = 0.82 / len(levels)
    solved = sweep[sweep.status.eq("optimal")]
    shown_levels = set()
    for k, w in enumerate(levels):
        ax = fig.add_axes([0.12 + panel_w * k, (0.10 + row_h * (rows - 1) + 0.03) * scale, panel_w - 0.09,
                           (row_h - 0.12) * scale])
        sub = solved[solved.coker_percent == w]
        for (_net, form), grp in sub.groupby(["network", "formulation"]):
            g = grp.sort_values("region_delta")
            colour = FORMULATION_COLOURS[form]
            ax.plot(g["region_delta"], 1e-3 * g["e_real_kw"], color=colour, linestyle=FORMULATION_STYLE[form],
                    linewidth=0.8)
            for lvl, style in LEVEL_MARKERS.items():
                pts = g[g["extrapolation_level"] == lvl]
                if pts.empty:
                    continue
                shown_levels.add(lvl)
                ax.scatter(pts["region_delta"], 1e-3 * pts["e_real_kw"], s=12, marker=style["marker"],
                           facecolors=colour if style["fill"] else "none", edgecolors=colour, linewidths=0.6, zorder=3)
        # Each blend on its own scale: the change with delta is small against the change between blends.
        ax.margins(y=0.25)
        ax.set_xlabel(r"Hull offset $\delta$" if rows == 1 else "")
        ax.set_ylabel(r"$E_{\mathrm{real}}$ (MW)" if k == 0 else "")
        _style_axis(ax, 3)
        if sub.empty:
            ax.text(0.5, 0.5, "No feasible point", transform=ax.transAxes, ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
        ax.text(0.0, 1.04, f"({'abcdefgh'[k]}) {w:g} vol%", transform=ax.transAxes, ha="left", va="bottom")
        if rows == 2:
            ax2 = fig.add_axes([0.12 + panel_w * k, 0.10 * scale, panel_w - 0.07, (row_h - 0.12) * scale])
            hv = hysys[hysys.coker_percent == w]
            for (_net, form), grp in hv.groupby(["network", "formulation"]):
                g = grp.sort_values("region_delta")
                ax2.plot(g["region_delta"], g["e_total_kw"] - g["hysys_e_total_kw"], color=FORMULATION_COLOURS[form],
                         linestyle=FORMULATION_STYLE[form], linewidth=0.8, marker="o", markersize=2.5)
            ax2.axhline(0.0, color=BLACK, linewidth=0.6)
            ax2.set_xlabel(r"Hull offset $\delta$")
            ax2.set_ylabel(r"$E_{\mathrm{total}}$, surrogate $-$ HYSYS (kW)" if k == 0 else "")
            _style_axis(ax2, 3)
    extra = [mpl.lines.Line2D([], [], marker=s["marker"], linestyle="none", color=BLACK,
                              markerfacecolor=BLACK if s["fill"] else "none", markersize=4, label=f"Level {lvl}")
             for lvl, s in LEVEL_MARKERS.items() if lvl in shown_levels]
    _sweep_legend(fig, extra, ncol=4)
    return fig


# Axis colours, each with its own marker, so the axes also differ in greyscale. H2/HC and T carry the argument (the
# shift of S and N from temperature to hydrogen supply); P and purity stay below 0.25 everywhere and are drawn in greys.
SOBOL_AXIS_STYLE = {
    "h2_hc_ratio": (BLUE, "o", "H$_2$/HC"), "inlet_temp_c": (VERMILION, "s", "$T_{\\mathrm{in}}$"),
    "reactor_pressure_kpa": (MUTED, "^", "$P$"),
    "recycle_h2_purity_tee": (MUTED_LIGHT, "D", "$y_{\\mathrm{H2}}$"),
}


def draw_sobol_by_level(table: pd.DataFrame, output_labels: Mapping[str, str], *, width_mm: float = 144.0) -> plt.Figure:
    """Sobol' indices of H2/HC, T, P and purity against the coker share at fixed blend, one panel per output
    (seven, plus the key): S_j solid with filled markers, S_Tj dashed with open markers, 95 % bootstrap bands.
    """
    width_in = width_mm / 25.4
    outputs = list(dict.fromkeys(table["output"]))
    n_col = 4
    n_row = int(np.ceil((len(outputs) + 1) / n_col))
    fig, axes = plt.subplots(n_row, n_col, figsize=(width_in, 0.33 * n_row * width_in), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.11, top=0.93, wspace=0.10, hspace=0.32)
    for ax, out in zip(axes.flat, outputs):
        sub = table[table.output == out]
        for axis_name, (colour, marker, _) in SOBOL_AXIS_STYLE.items():
            g = sub[sub.axis == axis_name].sort_values("coker_percent")
            w = g.coker_percent.to_numpy(float)
            for col, lo, hi, style, fill in (("S1", "S1_low", "S1_high", "-", colour),
                                             ("ST", "ST_low", "ST_high", "--", "white")):
                ax.fill_between(w, g[lo].clip(lower=0.0), g[hi].clip(upper=1.0), color=colour, alpha=0.20, linewidth=0)
                ax.plot(w, g[col], color=colour, linestyle=style, linewidth=0.8, marker=marker, markersize=3.0,
                        markerfacecolor=fill, markeredgewidth=0.6, markevery=5)
        ax.set_title(output_labels.get(out, out), pad=3)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlim(5.0, 35.0)
        ax.tick_params(direction="in", width=0.6)
        ax.xaxis.set_major_locator(MaxNLocator(4))
    key = axes.flat[len(outputs)]
    for ax in axes.flat[len(outputs) + 1:]:
        ax.axis("off")
    # Every panel with no output panel below it (the bottom row and the one above the key) carries the x axis.
    for idx, ax in enumerate(axes.flat[:len(outputs)]):
        if idx + n_col >= len(outputs):
            ax.tick_params(labelbottom=True)
            ax.set_xlabel("$w_{\\mathrm{coker}}$ (vol%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Sobol' index")
    key.axis("off")
    handles = [mpl.lines.Line2D([], [], color=c, marker=m, linewidth=0.8, markersize=3.0, label=lab)
               for c, m, lab in SOBOL_AXIS_STYLE.values()]
    handles += [mpl.lines.Line2D([], [], color=BLACK, linestyle="-", marker="o", markersize=3.0, linewidth=0.8,
                                 label="First order $S_j$"),
                mpl.lines.Line2D([], [], color=BLACK, linestyle="--", marker="o", markerfacecolor="white",
                                 markersize=3.0, linewidth=0.8, label="Total $S_{Tj}$")]
    # The bootstrap bands are narrower than the lines at N = 2^16 (widest 0.04), so they get no legend entry.
    key.legend(handles=handles, loc="center", frameon=False)
    return fig
