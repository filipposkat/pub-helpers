#!/usr/bin/env python3
"""Publication-safe figure helpers for confusion matrices, ROC, and PR curves.

Self-contained module depending only on ``numpy`` and ``matplotlib``.
Designed for exact journal column widths with zero silent ``bbox_inches='tight'``
resizing, Arial-first TrueType (Type 42) font embedding, and identical PNG/PDF
output for seamless Word-draft-to-vector-production workflows.

Quick usage
-----------
>>> from pub_figures import plot_confusion_matrix, plot_roc_curves, plot_pr_curves
>>> plot_confusion_matrix(cm, ["N", "CA", "OA", "H"], "cm_4class")
>>> plot_roc_curves({"Normal": {"fpr": fpr, "tpr": tpr, "auc": 0.92}}, "roc")
>>> plot_pr_curves({"Normal": {"recall": r, "precision": p, "ap": 0.87, "prevalence": 0.61}}, "pr")
"""
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import matplotlib
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "COL_WIDTH_1",
    "COL_WIDTH_1_5",
    "COL_WIDTH_2",
    "DEFAULT_DPI",
    "PUB_RC_PARAMS",
    "compact_count",
    "cm_metrics_summary",
    "plot_confusion_matrix",
    "plot_roc_curves",
    "plot_pr_curves",
    "plot_regression_bland_altman",
    "plot_feature_importances",
]

# Standard journal column widths (inches)
COL_WIDTH_1 = 3.45     # 1.0-column (87.6 mm — IEEE / IOP / Nature compatible)
COL_WIDTH_1_5 = 5.25   # 1.5-column (133.4 mm)
COL_WIDTH_2 = 7.00     # 2.0-column (177.8 mm)
DEFAULT_DPI = 400

# Scoped rcParams (never mutates global matplotlib state)
PUB_RC_PARAMS: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}

_SPINE_COLOR = "#444444"
_GRID_COLOR = "#E5E7EB"
_CURVE_COLOR = "#2171B5"
_PREV_COLOR = "#C0392B"
_CHANCE_COLOR = "#888888"

_TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else getattr(np, "trapz")


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------
def compact_count(n: int | float) -> str:
    """Format an integer count compactly (max ~4 chars) to prevent cell overflow."""
    n_int = int(round(float(n)))
    if n_int == 0:
        return "0"
    abs_n = abs(n_int)
    sign = "-" if n_int < 0 else ""
    if abs_n < 1_000:
        return f"{sign}{abs_n}"
    if abs_n < 1_000_000:
        val = abs_n / 1_000.0
        return f"{sign}{val:.1f}k" if val < 9.95 else f"{sign}{val:.0f}k"
    if abs_n < 1_000_000_000:
        val = abs_n / 1_000_000.0
        return f"{sign}{val:.1f}M" if val < 9.95 else f"{sign}{val:.0f}M"
    val = abs_n / 1_000_000_000.0
    return f"{sign}{val:.1f}B" if val < 9.95 else f"{sign}{val:.0f}B"


def _rel_luminance(rgb: tuple[float, float, float]) -> float:
    """WCAG 2.1 relative luminance for sRGB channels in [0, 1]."""
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (_lin(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _text_color_for_rgba(rgba: tuple[float, float, float, float]) -> str:
    """Choose #FFFFFF or #1A1A1A with strictly higher WCAG 2.1 contrast ratio."""
    l_bg = _rel_luminance(rgba[:3])
    l_dark = _rel_luminance((0x1A / 255.0, 0x1A / 255.0, 0x1A / 255.0))
    c_white = 1.05 / (l_bg + 0.05)
    c_dark = (l_bg + 0.05) / (l_dark + 0.05)
    return "#FFFFFF" if c_white >= c_dark else "#1A1A1A"


def _format_primary_value(val: float, fmt: Literal["percent", "proportion", "count"], count: int) -> str:
    if fmt == "percent":
        pct = val * 100.0
        if val == 0.0:
            return "0%"
        if pct >= 99.95:
            return "100%"
        return f"{pct:.1f}%"
    if fmt == "proportion":
        return f"{val:.2f}"
    if fmt == "count":
        return compact_count(count)
    raise ValueError(f"Unsupported primary_format: {fmt!r}")


def _save_figure(
    fig: mpl.figure.Figure,
    out_path: str | Path,
    *,
    formats: Sequence[str],
    dpi: int,
) -> list[Path]:
    """Save figure at exact figsize (bbox_inches=None) in each requested format."""
    base = Path(out_path)
    # Strip known figure extension if the caller passed e.g. "fig.png"
    if base.suffix.lower() in {".png", ".pdf", ".svg", ".eps", ".tif", ".tiff"}:
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for fmt in formats:
        ext = fmt.lstrip(".").lower()
        target = base.with_suffix(f".{ext}")
        if ext in {"pdf", "svg", "eps"}:
            fig.savefig(target, format=ext, bbox_inches=None, facecolor="white")
        else:
            fig.savefig(target, format=ext, dpi=dpi, bbox_inches=None, facecolor="white")
        saved.append(target)
    plt.close(fig)
    return saved


def _estimate_left_margin_in(y_labels: Sequence[str], tick_pt: float = 8.0, axis_pt: float = 8.5) -> float:
    """Estimate compact left margin from longest y-tick label (no clipping at bbox_inches=None)."""
    max_len = max((len(str(lbl)) for lbl in y_labels), default=1)
    # Approximate average sans-serif glyph width ≈ 0.56 em
    tick_w_in = (max_len * tick_pt * 0.56) / 72.0
    # Room for outer padding + ylabel + gap + tick labels + tick mark
    est = 0.08 + (axis_pt * 1.15) / 72.0 + 0.09 + tick_w_in + 0.09
    return float(np.clip(est, 0.50, 1.05))


def cm_metrics_summary(
    cm: np.ndarray,
    *,
    exclude_last_sentinel: bool = False,
) -> dict[str, float]:
    """Compute accuracy, macro precision, macro recall, and macro F1 from a confusion matrix.

    When ``exclude_last_sentinel=True`` (event-level matrices whose last row and column
    represent Spurious FP / Missed FN sentinels), macro metrics average only over the
    clinical classes ``cm[:-1, :-1]`` while still counting sentinel errors in FP/FN.
    """
    arr = np.asarray(cm, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square 2D confusion matrix, got shape {arr.shape}")

    n_all = arr.shape[0]
    n_cls = n_all - 1 if exclude_last_sentinel else n_all
    if n_cls <= 0:
        raise ValueError("Matrix must contain at least one non-sentinel class.")

    total = float(arr.sum())
    clinical_diag = np.diag(arr[:n_cls, :n_cls])
    acc = float(clinical_diag.sum() / total) if total > 0 else 0.0

    precs, recs, f1s = [], [], []
    for i in range(n_cls):
        tp = float(arr[i, i])
        fp = float(arr[:, i].sum() - tp)
        fn = float(arr[i, :].sum() - tp)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(f1)

    return {
        "accuracy": acc,
        "macro_precision": float(np.mean(precs)),
        "macro_recall": float(np.mean(recs)),
        "macro_f1": float(np.mean(f1s)),
    }


# ---------------------------------------------------------------------------
# Confusion matrix plotter
# ---------------------------------------------------------------------------
def plot_confusion_matrix(
    cm: np.ndarray,
    labels: Sequence[str],
    out_path: str | Path | None = None,
    *,
    x_labels: Sequence[str] | None = None,
    normalize: Literal["true", "pred", "all", "none"] = "true",
    primary_format: Literal["percent", "proportion", "count"] = "percent",
    cmap: str = "Blues",
    width_in: float = COL_WIDTH_1,
    dpi: int = DEFAULT_DPI,
    formats: Sequence[str] = ("png", "pdf"),
    title: str | None = None,
    xlabel: str = "Predicted",
    ylabel: str = "True",
    show_colorbar: bool = True,
    show_counts: bool = True,
    mask_bottom_right: bool = False,
    sentinel_divider: bool = False,
    left_margin_in: float | None = None,
    right_cb_pad_in: float = 0.39,
    bottom_margin_in: float = 0.48,
    top_margin_in: float | None = None,
    xlabel_rotation: float = 0.0,
) -> list[Path] | mpl.figure.Figure:
    """Plot a publication-safe square confusion matrix at exact ``width_in``.

    Parameters
    ----------
    cm:
        Square integer confusion matrix of shape ``(N, N)`` (rows = true, cols = predicted).
    labels:
        Row (y-axis) class labels. Also used for columns unless ``x_labels`` is given.
    out_path:
        Output path stem (extensions from ``formats`` are applied). If ``None``, returns
        the ``matplotlib.figure.Figure`` instead of saving and closing.
    x_labels:
        Optional distinct column (x-axis) labels (useful for event-level matrices with
        ``Spurious`` rows and ``Missed`` columns).
    normalize:
        ``"true"`` (row-normalized), ``"pred"`` (column-normalized), ``"all"``, or ``"none"``.
    primary_format:
        Cell headline text format: ``"percent"`` (``92.5%``), ``"proportion"`` (``0.92``),
        or ``"count"`` (``229M``). When ``normalize == "none"``, defaults visually to counts.
    title:
        Optional single-line title drawn above the matrix. Defaults to ``None`` so
        embedded manuscript PNGs and uploaded production PDFs stay identical.
    mask_bottom_right:
        Mask cell ``(-1, -1)`` in neutral gray with an em-dash ``"—"`` (for sentinel
        ``(Spurious, Missed)`` cells in event-level confusion matrices).
    sentinel_divider:
        Draw darker divider lines separating the ``(N-1) x (N-1)`` clinical submatrix
        from the last sentinel row and column.
    """
    arr = np.asarray(cm, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square 2D confusion matrix, got shape {arr.shape}")
    n_rows, n_cols = arr.shape
    y_lbls = list(labels)
    x_lbls = list(x_labels) if x_labels is not None else y_lbls
    if len(y_lbls) != n_rows or len(x_lbls) != n_cols:
        raise ValueError(f"Label count mismatch: cm={arr.shape}, y={len(y_lbls)}, x={len(x_lbls)}")

    # Normalization
    arr_f = arr.astype(np.float64)
    if normalize == "true":
        denom = arr_f.sum(axis=1, keepdims=True)
        cm_norm = np.divide(arr_f, np.where(denom == 0, 1.0, denom))
        vmin, vmax = 0.0, 1.0
    elif normalize == "pred":
        denom = arr_f.sum(axis=0, keepdims=True)
        cm_norm = np.divide(arr_f, np.where(denom == 0, 1.0, denom))
        vmin, vmax = 0.0, 1.0
    elif normalize == "all":
        total = float(arr_f.sum())
        cm_norm = arr_f / total if total > 0 else np.zeros_like(arr_f)
        vmin, vmax = 0.0, 1.0
    elif normalize == "none":
        cm_norm = arr_f.copy()
        vmin, vmax = 0.0, float(arr_f.max()) if arr_f.size and arr_f.max() > 0 else 1.0
    else:
        raise ValueError(f"Unsupported normalize mode: {normalize!r}")

    eff_primary = "count" if normalize == "none" else primary_format
    eff_show_counts = show_counts and (eff_primary != "count")

    # Font sizes (at 1:1 physical print scale)
    fs_title = 9.0
    fs_axis = 8.5
    fs_tick = 8.0
    fs_cbar = 7.0
    if n_cols <= 4:
        fs_prim, fs_sec, y_off = 8.0, 7.0, 0.036
    elif n_cols == 5:
        fs_prim, fs_sec, y_off = 7.5, 6.5, 0.032
    else:
        fs_prim, fs_sec, y_off = 6.5, 5.5, 0.028

    # Exact physical geometry (inches)
    eff_left = left_margin_in if left_margin_in is not None else _estimate_left_margin_in(y_lbls, fs_tick, fs_axis)
    eff_top = top_margin_in if top_margin_in is not None else (0.30 if title else 0.08)
    cb_gap_in = 0.065 if show_colorbar else 0.0
    cb_w_in = 0.10 if show_colorbar else 0.0
    eff_right = right_cb_pad_in if show_colorbar else 0.12

    ax_w_in = width_in - eff_left - cb_gap_in - cb_w_in - eff_right
    if ax_w_in <= 0.5:
        raise ValueError(
            f"Margins leave insufficient heatmap width ({ax_w_in:.2f} in) for width_in={width_in}."
        )
    ax_h_in = ax_w_in
    fig_h_in = bottom_margin_in + ax_h_in + eff_top

    with mpl.rc_context(PUB_RC_PARAMS):
        fig = plt.figure(figsize=(width_in, fig_h_in), facecolor="white")
        ax = fig.add_axes([
            eff_left / width_in,
            bottom_margin_in / fig_h_in,
            ax_w_in / width_in,
            ax_h_in / fig_h_in,
        ])

        cmap_obj = mpl.colormaps[cmap]
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

        display_arr = cm_norm.copy()
        if mask_bottom_right:
            display_arr = np.ma.masked_array(display_arr, mask=np.zeros_like(display_arr, dtype=bool))
            display_arr.mask[-1, -1] = True
            cmap_obj = cmap_obj.copy()
            cmap_obj.set_bad(color="#EAECEF")

        im = ax.imshow(display_arr, cmap=cmap_obj, norm=norm, aspect="equal", interpolation="nearest")

        # Crisp white cell dividers
        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=0.75)
        ax.tick_params(which="minor", bottom=False, left=False)

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(_SPINE_COLOR)
            spine.set_linewidth(0.6)

        if sentinel_divider and n_rows >= 2:
            sep = n_rows - 1.5
            ax.axhline(sep, color="#4A4A4A", linewidth=0.9, zorder=4)
            ax.axvline(sep, color="#4A4A4A", linewidth=0.9, zorder=4)

        if mask_bottom_right:
            rect = mpatches.Rectangle(
                (n_cols - 1.5, n_rows - 1.5), 1.0, 1.0,
                facecolor="#EAECEF", edgecolor="#4A4A4A", linewidth=0.6, zorder=3,
            )
            ax.add_patch(rect)

        for i in range(n_rows):
            for j in range(n_cols):
                if mask_bottom_right and i == n_rows - 1 and j == n_cols - 1:
                    ax.text(
                        j, i, "—",
                        ha="center", va="center",
                        fontsize=fs_prim + 1.0, color="#666666", zorder=5,
                    )
                    continue
                val = float(cm_norm[i, j])
                cnt = int(arr[i, j])
                fg = _text_color_for_rgba(cmap_obj(norm(val)))
                prim_txt = _format_primary_value(val, eff_primary, cnt)
                if eff_show_counts:
                    ax.text(
                        j, i - y_off, prim_txt,
                        ha="center", va="bottom",
                        fontsize=fs_prim, fontweight="bold", color=fg, zorder=5,
                    )
                    ax.text(
                        j, i + y_off, compact_count(cnt),
                        ha="center", va="top",
                        fontsize=fs_sec, fontweight="normal", color=fg, alpha=0.92, zorder=5,
                    )
                else:
                    ax.text(
                        j, i, prim_txt,
                        ha="center", va="center",
                        fontsize=fs_prim, fontweight="bold", color=fg, zorder=5,
                    )

        ax.set_xticks(np.arange(n_cols))
        ax.set_yticks(np.arange(n_rows))
        ha_x = "center" if xlabel_rotation == 0.0 else "right"
        ax.set_xticklabels(x_lbls, fontsize=fs_tick, rotation=xlabel_rotation, ha=ha_x)
        ax.set_yticklabels(y_lbls, fontsize=fs_tick, rotation=0, va="center")
        ax.tick_params(axis="both", which="major", length=2.5, width=0.5, pad=3, color=_SPINE_COLOR)

        if xlabel:
            ax.set_xlabel(xlabel, fontsize=fs_axis, labelpad=5, color="#1A1A1A")
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=fs_axis, labelpad=5, color="#1A1A1A")
        if title:
            ax.set_title(title, fontsize=fs_title, fontweight="normal", pad=8, color="#111111")

        if show_colorbar:
            cax = fig.add_axes([
                (eff_left + ax_w_in + cb_gap_in) / width_in,
                bottom_margin_in / fig_h_in,
                cb_w_in / width_in,
                ax_h_in / fig_h_in,
            ])
            cbar = fig.colorbar(im, cax=cax)
            cbar.outline.set_edgecolor(_SPINE_COLOR)
            cbar.outline.set_linewidth(0.5)
            cbar.ax.tick_params(labelsize=fs_cbar, length=2.0, width=0.5, pad=2, color=_SPINE_COLOR)
            if normalize != "none":
                ticks = [0.0, 0.25, 0.50, 0.75, 1.0]
                cbar.set_ticks(ticks)
                if eff_primary == "percent":
                    cbar.set_ticklabels([f"{int(t * 100)}%" for t in ticks])
                else:
                    cbar.set_ticklabels([f"{t:.2f}" for t in ticks])

        if out_path is not None:
            return _save_figure(fig, out_path, formats=formats, dpi=dpi)

    return fig


# ---------------------------------------------------------------------------
# ROC & PR curve grid plotters
# ---------------------------------------------------------------------------
def _auto_grid_layout(n_plots: int, width_in: float | None, n_cols: int | None) -> tuple[float, int]:
    """Select exact journal column width and max columns per row."""
    if n_cols is None:
        if n_plots == 1:
            n_cols = 1
        elif n_plots == 2:
            n_cols = 2
        elif n_plots == 3:
            n_cols = 3
        elif n_plots == 4:
            n_cols = 4
        elif n_plots in (5, 6):
            n_cols = 3
        else:
            n_cols = 4

    if width_in is None:
        if n_cols <= 2:
            width_in = COL_WIDTH_1
        elif n_cols == 3:
            width_in = COL_WIDTH_1_5
        else:
            width_in = COL_WIDTH_2

    return float(width_in), int(n_cols)


def _clean_pr_points(recall: Sequence[float], precision: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Drop degenerate Recall==0 sentinel points (TP=0, FP=0) to avoid fake vertical drops."""
    r = np.asarray(recall, dtype=np.float64)
    p = np.asarray(precision, dtype=np.float64)
    mask = r > 0.0
    if not np.any(mask):
        return r, p
    r, p = r[mask], p[mask]
    order = np.argsort(r, kind="mergesort")
    return r[order], p[order]


def _extract_curve(entry: Mapping[str, Any], kind: Literal["roc", "pr"]) -> dict[str, Any]:
    """Accept flexible standard dict keys for ROC/PR curves."""
    if kind == "roc":
        x = entry.get("fpr", entry.get("average_fpr"))
        y = entry.get("tpr", entry.get("average_tpr"))
        score = entry.get("auc", entry.get("average_auc"))
        if x is None or y is None:
            raise KeyError("ROC entry must provide ('fpr', 'tpr') or ('average_fpr', 'average_tpr').")
        xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if score is None:
            order = np.argsort(xa)
            score = float(_TRAPZ(ya[order], xa[order]))
        return {"x": xa, "y": ya, "score": float(score), "prevalence": None}

    x = entry.get("recall", entry.get("average_recall"))
    y = entry.get("precision", entry.get("average_precision"))
    score = entry.get("ap", entry.get("apr"))
    prev = entry.get("prevalence")
    if x is None or y is None:
        raise KeyError("PR entry must provide ('recall', 'precision') or ('average_recall', 'average_precision').")
    xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if score is None:
        order = np.argsort(xa)
        score = float(_TRAPZ(ya[order], xa[order]))
    return {"x": xa, "y": ya, "score": float(score), "prevalence": float(prev) if prev is not None else None}


def _plot_curve_grid(
    curves: Mapping[str, Mapping[str, Any]],
    kind: Literal["roc", "pr"],
    out_path: str | Path | None = None,
    *,
    width_in: float | None = None,
    n_cols: int | None = None,
    center_last_row: bool = True,
    dpi: int = DEFAULT_DPI,
    formats: Sequence[str] = ("png", "pdf"),
    curve_color: str = _CURVE_COLOR,
    baseline_color: str | None = None,
    score_decimals: int = 3,
    show_chance: bool = True,
    clean_zero_recall_spike: bool = True,
    col_gap_in: float = 0.26,
    row_gap_in: float = 0.44,
    left_margin_in: float = 0.50,
    right_margin_in: float = 0.14,
    top_margin_in: float = 0.24,
    bottom_margin_in: float = 0.40,
) -> list[Path] | mpl.figure.Figure:
    """Shared engine for publication-safe ROC and PR curve grids."""
    items = list(curves.items())
    if not items:
        raise ValueError("curves mapping must not be empty.")

    eff_w_in, max_cols = _auto_grid_layout(len(items), width_in, n_cols)
    rows = [items[i:i + max_cols] for i in range(0, len(items), max_cols)]
    n_rows = len(rows)

    panel_in = (eff_w_in - left_margin_in - right_margin_in - (max_cols - 1) * col_gap_in) / max_cols
    if panel_in <= 0.4:
        raise ValueError(f"Panel size ({panel_in:.2f} in) too small for width_in={eff_w_in}, n_cols={max_cols}.")
    fig_h_in = bottom_margin_in + n_rows * panel_in + (n_rows - 1) * row_gap_in + top_margin_in

    fs_title = 8.5
    fs_axis = 8.5
    fs_tick = 7.5
    fs_legend = 7.0

    if kind == "roc":
        x_label, y_label, score_lbl = "FPR", "TPR", "AUC"
        eff_base_color = baseline_color or _CHANCE_COLOR
    else:
        x_label, y_label, score_lbl = "Recall", "Precision", "AP"
        eff_base_color = baseline_color or _PREV_COLOR

    with mpl.rc_context(PUB_RC_PARAMS):
        fig = plt.figure(figsize=(eff_w_in, fig_h_in), facecolor="white")
        grid_w_in = max_cols * panel_in + (max_cols - 1) * col_gap_in

        for r_idx, row_items in enumerate(rows):
            n_cols_row = len(row_items)
            row_w_in = n_cols_row * panel_in + (n_cols_row - 1) * col_gap_in
            row_left_in = left_margin_in + ((grid_w_in - row_w_in) / 2.0 if center_last_row else 0.0)
            row_bottom_in = bottom_margin_in + (n_rows - 1 - r_idx) * (panel_in + row_gap_in)

            for c_idx, (panel_name, entry) in enumerate(row_items):
                parsed = _extract_curve(entry, kind)
                ax = fig.add_axes([
                    (row_left_in + c_idx * (panel_in + col_gap_in)) / eff_w_in,
                    row_bottom_in / fig_h_in,
                    panel_in / eff_w_in,
                    panel_in / fig_h_in,
                ])
                ax.set_facecolor("white")
                ax.grid(True, which="major", color=_GRID_COLOR, linewidth=0.55, zorder=0)
                ax.set_axisbelow(True)

                if parsed["x"].size == 0 or parsed["y"].size == 0:
                    ax.set_axis_off()
                    continue

                if kind == "roc":
                    if show_chance:
                        ax.plot(
                            [0.0, 1.0], [0.0, 1.0],
                            color=eff_base_color, linestyle="--", linewidth=0.85,
                            zorder=1, label="Chance",
                        )
                    ax.plot(
                        parsed["x"], parsed["y"],
                        color=curve_color, linewidth=1.4,
                        zorder=2, label=f"{score_lbl} = {parsed['score']:.{score_decimals}f}",
                    )
                    leg_loc = "lower right"
                else:
                    xr, yr = (
                        _clean_pr_points(parsed["x"], parsed["y"])
                        if clean_zero_recall_spike
                        else (parsed["x"], parsed["y"])
                    )
                    ax.plot(
                        xr, yr,
                        color=curve_color, linewidth=1.4,
                        zorder=2, label=f"{score_lbl} = {parsed['score']:.{score_decimals}f}",
                    )
                    prev = parsed["prevalence"]
                    if prev is not None:
                        prev_pct = 100.0 * prev
                        prev_fmt = f"{prev_pct:.2f}%" if prev_pct < 10.0 else f"{prev_pct:.1f}%"
                        ax.axhline(
                            y=prev,
                            color=eff_base_color, linestyle="--", linewidth=0.9,
                            alpha=0.85, zorder=1, label=f"Prev. {prev_fmt}",
                        )
                    leg_loc = "lower left" if (prev is not None and prev > 0.5) else "upper right"

                ax.legend(
                    loc=leg_loc,
                    fontsize=fs_legend,
                    frameon=True,
                    facecolor="white",
                    framealpha=0.88,
                    edgecolor="none",
                    handlelength=1.4,
                    handletextpad=0.45,
                    borderpad=0.25,
                    labelspacing=0.25,
                )

                ax.set_xlim(0.0, 1.0)
                ax.set_ylim(0.0, 1.03)
                ax.set_xticks([0.0, 0.5, 1.0])
                ax.set_xticklabels(["0.0", "0.5", "1.0"], fontsize=fs_tick)
                ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
                if c_idx == 0:
                    ax.set_yticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=fs_tick)
                    ax.set_ylabel(y_label, fontsize=fs_axis, labelpad=4, color="#1A1A1A")
                else:
                    ax.set_yticklabels([])

                ax.set_xlabel(x_label, fontsize=fs_axis, labelpad=3, color="#1A1A1A")
                ax.set_title(str(panel_name), fontsize=fs_title, fontweight="normal", pad=5, color="#111111")
                ax.tick_params(axis="both", which="major", length=2.5, width=0.5, pad=2.5, color=_SPINE_COLOR)
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_edgecolor(_SPINE_COLOR)
                    spine.set_linewidth(0.6)

        if out_path is not None:
            return _save_figure(fig, out_path, formats=formats, dpi=dpi)

    return fig


def plot_roc_curves(
    curves: Mapping[str, Mapping[str, Any]],
    out_path: str | Path | None = None,
    *,
    width_in: float | None = None,
    n_cols: int | None = None,
    center_last_row: bool = True,
    dpi: int = DEFAULT_DPI,
    formats: Sequence[str] = ("png", "pdf"),
    curve_color: str = _CURVE_COLOR,
    chance_color: str = _CHANCE_COLOR,
    show_chance: bool = True,
    score_decimals: int = 3,
) -> list[Path] | mpl.figure.Figure:
    """Plot a publication-safe grid of ROC curves.

    Each value in ``curves`` must be a dict with ``("fpr", "tpr")`` (or
    ``("average_fpr", "average_tpr")``) and optional ``"auc"`` / ``"average_auc"``.
    If ``auc`` is omitted, it is computed via trapezoidal integration.
    """
    return _plot_curve_grid(
        curves,
        "roc",
        out_path,
        width_in=width_in,
        n_cols=n_cols,
        center_last_row=center_last_row,
        dpi=dpi,
        formats=formats,
        curve_color=curve_color,
        baseline_color=chance_color,
        show_chance=show_chance,
        score_decimals=score_decimals,
    )


def plot_pr_curves(
    curves: Mapping[str, Mapping[str, Any]],
    out_path: str | Path | None = None,
    *,
    width_in: float | None = None,
    n_cols: int | None = None,
    center_last_row: bool = True,
    dpi: int = DEFAULT_DPI,
    formats: Sequence[str] = ("png", "pdf"),
    curve_color: str = _CURVE_COLOR,
    prevalence_color: str = _PREV_COLOR,
    clean_zero_recall_spike: bool = True,
    score_decimals: int = 3,
) -> list[Path] | mpl.figure.Figure:
    """Plot a publication-safe grid of Precision–Recall curves.

    Each value in ``curves`` must be a dict with ``("recall", "precision")`` (or
    ``("average_recall", "average_precision")``), optional ``"ap"`` / ``"apr"``,
    and optional ``"prevalence"`` (float in ``[0, 1]``).
    """
    return _plot_curve_grid(
        curves,
        "pr",
        out_path,
        width_in=width_in,
        n_cols=n_cols,
        center_last_row=center_last_row,
        dpi=dpi,
        formats=formats,
        curve_color=curve_color,
        baseline_color=prevalence_color,
        clean_zero_recall_spike=clean_zero_recall_spike,
        score_decimals=score_decimals,
    )


# ---------------------------------------------------------------------------
# Regression + Bland-Altman & Feature Importance plotters
# ---------------------------------------------------------------------------
def _ols_with_ci(x: np.ndarray, y: np.ndarray, x_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simple OLS regression line with approximate 95% confidence band for the mean."""
    n = len(x)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    sxx = float(np.sum((x - x_mean) ** 2))
    if sxx <= 0.0:
        flat = np.full_like(x_grid, y_mean, dtype=np.float64)
        return flat, flat, flat
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / sxx)
    intercept = y_mean - slope * x_mean
    y_fit = intercept + slope * x_grid
    resid = y - (intercept + slope * x)
    s_err = float(np.sqrt(np.sum(resid ** 2) / max(n - 2, 1)))
    t_crit = 1.96 if n > 120 else 2.0
    se_mean = s_err * np.sqrt(1.0 / n + ((x_grid - x_mean) ** 2) / sxx)
    return y_fit, y_fit - t_crit * se_mean, y_fit + t_crit * se_mean


def _wrap_axis_label(text: str, panel_in: float, font_pt: float = 8.5) -> str:
    """Wrap long axis labels cleanly to avoid spilling into adjacent subplots."""
    # ~0.52 em average glyph width leaves comfortable side clearance
    max_chars = max(int((panel_in * 72.0) / (font_pt * 0.52)), 16)
    if len(text) <= max_chars:
        return text
    return textwrap.fill(text, width=max_chars, break_long_words=False, break_on_hyphens=False)


def _adaptive_ba_decimals(scale: float) -> int:
    """Pick clean decimal precision for Bland-Altman Bias & LoA labels."""
    if scale < 0.1:
        return 3
    if scale < 5.0:
        return 2
    return 1


def _fmt_signed(val: float, dec: int) -> str:
    """Format signed value without producing '-0.00'."""
    if abs(round(val, dec)) == 0.0:
        return f"{0.0:.{dec}f}"
    return f"{val:+.{dec}f}"


def plot_regression_bland_altman(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    out_path: str | Path | None = None,
    *,
    target_name: str = "",
    unit: str = "",
    r2_ci: tuple[float, float] | None = None,
    extra_metrics: Sequence[Literal["mae", "rmse"]] = (),
    width_in: float = COL_WIDTH_1_5,
    dpi: int = DEFAULT_DPI,
    formats: Sequence[str] = ("png", "pdf"),
    point_color: str = _CURVE_COLOR,
    fit_color: str = "#1B4F72",
    identity_color: str = _CHANCE_COLOR,
    bias_color: str = "#333333",
    loa_color: str = _PREV_COLOR,
    point_size: float = 9.0,
    point_alpha: float = 0.52,
    show_identity: bool = True,
    show_ols: bool = True,
    show_ci_band: bool = True,
    panel_labels: tuple[str, str] | None = None,
    title: str | None = None,
) -> list[Path] | mpl.figure.Figure:
    """Plot side-by-side Regression (True vs. Predicted) and Bland–Altman agreement panels.

    Uses ``ddof=1`` (sample SD) for Bland–Altman limits of agreement (Bias ± 1.96 SD),
    defaults to ``R²``-only in the scatter legend (optional ``extra_metrics=("mae", "rmse")``),
    and wraps long ``target_name`` axis labels automatically so panels never collide.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.size == 0 or yt.shape != yp.shape:
        raise ValueError(f"Expected matching non-empty 1D arrays, got {yt.shape} and {yp.shape}.")

    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))

    mean_vals = 0.5 * (yt + yp)
    diff_vals = yt - yp
    bias = float(np.mean(diff_vals))
    sd = float(np.std(diff_vals, ddof=1)) if diff_vals.size > 1 else 0.0
    loa_hi = bias + 1.96 * sd
    loa_lo = bias - 1.96 * sd
    ba_dec = _adaptive_ba_decimals(max(abs(loa_hi), abs(loa_lo), abs(bias)))

    # Initial label strings
    unit_suffix = f" ({unit})" if unit else ""
    tgt_part = f" {target_name}" if target_name else ""
    raw_x1 = f"Predicted{tgt_part}{unit_suffix}"
    raw_y1 = f"True{tgt_part}{unit_suffix}"
    raw_x2 = f"Mean of True & Predicted{unit_suffix}"
    raw_y2 = f"True − Predicted{unit_suffix}"

    # Two-pass layout so wrapped 2-line axis labels never clip or collide
    fs_axis = 8.5
    fs_tick = 7.5
    left_in = 0.56
    mid_gap_in = 0.64
    right_in = 0.16
    top_in = 0.12
    if title:
        top_in = 0.30
    elif panel_labels is not None:
        top_in = 0.24
    bottom_in = 0.44

    est_panel = (width_in - left_in - mid_gap_in - right_in) / 2.0
    x1_lbl = _wrap_axis_label(raw_x1, est_panel, fs_axis)
    y1_lbl = _wrap_axis_label(raw_y1, est_panel, fs_axis)
    x2_lbl = _wrap_axis_label(raw_x2, est_panel, fs_axis)
    y2_lbl = _wrap_axis_label(raw_y2, est_panel, fs_axis)

    if "\n" in y1_lbl:
        left_in += 0.15
    if "\n" in y2_lbl:
        mid_gap_in += 0.15
    if "\n" in x1_lbl or "\n" in x2_lbl:
        bottom_in += 0.15

    panel_in = (width_in - left_in - mid_gap_in - right_in) / 2.0
    if panel_in <= 0.6:
        raise ValueError(f"Insufficient panel width ({panel_in:.2f} in) for width_in={width_in}.")
    fig_h_in = bottom_in + panel_in + top_in

    with mpl.rc_context(PUB_RC_PARAMS):
        fig = plt.figure(figsize=(width_in, fig_h_in), facecolor="white")
        ax1 = fig.add_axes([left_in / width_in, bottom_in / fig_h_in, panel_in / width_in, panel_in / fig_h_in])
        ax2 = fig.add_axes([
            (left_in + panel_in + mid_gap_in) / width_in,
            bottom_in / fig_h_in,
            panel_in / width_in,
            panel_in / fig_h_in,
        ])

        for ax in (ax1, ax2):
            ax.set_facecolor("white")
            ax.grid(True, which="major", color=_GRID_COLOR, linewidth=0.55, zorder=0)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(_SPINE_COLOR)
                spine.set_linewidth(0.6)
            ax.tick_params(axis="both", which="major", labelsize=fs_tick, length=2.5, width=0.5, pad=2.5, color=_SPINE_COLOR)

        # --- Left panel: True vs Predicted ---
        lo = min(float(yt.min()), float(yp.min()))
        hi = max(float(yt.max()), float(yp.max()))
        span = max(hi - lo, 1e-6)
        lim = (lo - 0.05 * span, hi + 0.05 * span)

        if show_identity:
            ax1.plot(lim, lim, color=identity_color, linestyle="--", linewidth=0.85, zorder=1, label="Identity (y = x)")
        ax1.scatter(yp, yt, s=point_size, color=point_color, alpha=point_alpha, edgecolors="none", zorder=2)

        r2_txt = f"R² = {r2:.2f} [{r2_ci[0]:.2f}–{r2_ci[1]:.2f}]" if r2_ci else f"R² = {r2:.2f}"
        if show_ols:
            x_grid = np.linspace(float(yp.min()), float(yp.max()), 100)
            y_fit, y_lo, y_hi = _ols_with_ci(yp, yt, x_grid)
            if show_ci_band:
                ax1.fill_between(x_grid, y_lo, y_hi, color=fit_color, alpha=0.14, linewidth=0, zorder=3)
            ax1.plot(x_grid, y_fit, color=fit_color, linewidth=1.35, zorder=4, label=f"OLS ({r2_txt})")
        else:
            ax1.plot([], [], linestyle="none", label=r2_txt)

        metric_dec = _adaptive_ba_decimals(span)
        unit_sp = f" {unit}" if unit else ""
        for metric_key in extra_metrics:
            mk = metric_key.lower()
            if mk == "mae":
                ax1.plot([], [], linestyle="none", label=f"MAE = {mae:.{metric_dec}f}{unit_sp}")
            elif mk == "rmse":
                ax1.plot([], [], linestyle="none", label=f"RMSE = {rmse:.{metric_dec}f}{unit_sp}")
            else:
                raise ValueError(f"Unknown extra_metrics entry: {metric_key!r} (expected 'mae' or 'rmse').")

        ax1.set_xlim(lim)
        ax1.set_ylim(lim)
        ax1.set_xlabel(x1_lbl, fontsize=fs_axis, labelpad=4, color="#1A1A1A")
        ax1.set_ylabel(y1_lbl, fontsize=fs_axis, labelpad=4, color="#1A1A1A")
        ax1.legend(
            loc="upper left",
            fontsize=6.5,
            frameon=True,
            facecolor="white",
            framealpha=0.88,
            edgecolor="none",
            handlelength=1.3,
            handletextpad=0.45,
            borderpad=0.25,
            labelspacing=0.22,
        )

        # --- Right panel: Bland–Altman ---
        x_span = max(float(mean_vals.max() - mean_vals.min()), 1e-6)
        ax2.set_xlim(float(mean_vals.min()) - 0.05 * x_span, float(mean_vals.max()) + 0.05 * x_span)

        y_min = min(float(diff_vals.min()), loa_lo)
        y_max = max(float(diff_vals.max()), loa_hi)
        y_span = max(y_max - y_min, 1e-6)
        ax2.set_ylim(y_min - 0.14 * y_span, y_max + 0.14 * y_span)

        ax2.scatter(mean_vals, diff_vals, s=point_size, color=point_color, alpha=point_alpha, edgecolors="none", zorder=2)
        ax2.axhline(bias, color=bias_color, linestyle="-", linewidth=1.0, zorder=3)
        ax2.axhline(loa_hi, color=loa_color, linestyle="--", linewidth=0.9, zorder=3)
        ax2.axhline(loa_lo, color=loa_color, linestyle="--", linewidth=0.9, zorder=3)

        x_lim2 = ax2.get_xlim()
        x_text = float(x_lim2[1]) - 0.025 * (x_lim2[1] - x_lim2[0])
        lbl_kw = dict(
            ha="right",
            fontsize=6.4,
            zorder=5,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
        )
        ax2.text(x_text, loa_hi + 0.025 * y_span, f"+1.96 SD: {_fmt_signed(loa_hi, ba_dec)}", va="bottom", color=loa_color, **lbl_kw)
        ax2.text(x_text, bias + 0.025 * y_span, f"Bias: {_fmt_signed(bias, ba_dec)}", va="bottom", color=bias_color, **lbl_kw)
        ax2.text(x_text, loa_lo - 0.025 * y_span, f"−1.96 SD: {_fmt_signed(loa_lo, ba_dec)}", va="top", color=loa_color, **lbl_kw)

        ax2.set_xlabel(x2_lbl, fontsize=fs_axis, labelpad=4, color="#1A1A1A")
        ax2.set_ylabel(y2_lbl, fontsize=fs_axis, labelpad=4, color="#1A1A1A")

        if panel_labels is not None:
            ax1.text(0.0, 1.03, panel_labels[0], transform=ax1.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left", color="#111111")
            ax2.text(0.0, 1.03, panel_labels[1], transform=ax2.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left", color="#111111")
        if title:
            fig.suptitle(title, fontsize=9.0, fontweight="normal", y=0.98, color="#111111")

        if out_path is not None:
            return _save_figure(fig, out_path, formats=formats, dpi=dpi)

    return fig


def plot_feature_importances(
    names: Sequence[str],
    values: Sequence[float],
    out_path: str | Path | None = None,
    *,
    top_k: int | None = 20,
    label_map: Mapping[str, str] | None = None,
    width_in: float = COL_WIDTH_1_5,
    dpi: int = DEFAULT_DPI,
    formats: Sequence[str] = ("png", "pdf"),
    xlabel: str = "Standardized Coefficient",
    pos_color: str = _CURVE_COLOR,
    neg_color: str = _PREV_COLOR,
    show_legend: bool = True,
    title: str | None = None,
    left_margin_in: float | None = None,
) -> list[Path] | mpl.figure.Figure:
    """Plot diverging horizontal Top-K feature importance bars at exact ``width_in``."""
    arr_n = np.asarray([label_map.get(n, n) if label_map else n for n in names], dtype=object)
    arr_v = np.asarray(values, dtype=np.float64)
    if arr_n.size == 0 or arr_n.shape != arr_v.shape:
        raise ValueError(f"Expected matching non-empty 1D sequences, got {arr_n.shape} and {arr_v.shape}.")

    order = np.argsort(np.abs(arr_v))[::-1]
    if top_k is not None:
        order = order[: int(top_k)]
    sel_n = arr_n[order][::-1]
    sel_v = arr_v[order][::-1]
    colors = [pos_color if v >= 0 else neg_color for v in sel_v]

    tick_pt = 7.5 if width_in >= 4.5 else 7.0
    right_in = 0.16
    top_in = 0.28 if title else 0.10
    bottom_in = 0.42
    bar_h_in = 0.155
    plot_h_in = len(sel_n) * bar_h_in + 0.14

    if left_margin_in is None:
        max_len = max((len(str(s)) for s in sel_n), default=6)
        est_left = 0.14 + (max_len * tick_pt * 0.56) / 72.0
        eff_left = float(np.clip(est_left, 0.90, width_in * 0.48))
    else:
        eff_left = float(left_margin_in)

    plot_w_in = width_in - eff_left - right_in
    if plot_w_in <= 0.6:
        raise ValueError(f"Margins leave insufficient plot width ({plot_w_in:.2f} in) for width_in={width_in}.")
    fig_h_in = bottom_in + plot_h_in + top_in

    with mpl.rc_context(PUB_RC_PARAMS):
        fig = plt.figure(figsize=(width_in, fig_h_in), facecolor="white")
        ax = fig.add_axes([
            eff_left / width_in,
            bottom_in / fig_h_in,
            plot_w_in / width_in,
            plot_h_in / fig_h_in,
        ])
        ax.set_facecolor("white")
        ax.grid(True, axis="x", which="major", color=_GRID_COLOR, linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)

        y_pos = np.arange(len(sel_n))
        ax.barh(y_pos, sel_v, height=0.68, color=colors, edgecolor="none", zorder=2)
        ax.axvline(0.0, color="#333333", linewidth=0.85, zorder=3)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(sel_n, fontsize=tick_pt, color="#1A1A1A")
        ax.set_ylim(-0.65, len(sel_n) - 0.35)
        ax.set_xlabel(xlabel, fontsize=8.5, labelpad=4, color="#1A1A1A")
        ax.tick_params(axis="x", which="major", labelsize=7.5, length=2.5, width=0.5, pad=2.5, color=_SPINE_COLOR)
        ax.tick_params(axis="y", which="major", length=2.0, width=0.5, pad=3.0, color=_SPINE_COLOR)

        v_min, v_max = float(sel_v.min()), float(sel_v.max())
        span = max(v_max - v_min, 1e-6)
        x_lo = min(v_min, 0.0) - (0.08 * span if v_min < 0 else 0.0)
        x_hi = max(v_max, 0.0) + (0.08 * span if v_max > 0 else 0.0)
        ax.set_xlim(x_lo, x_hi)

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(_SPINE_COLOR)
            spine.set_linewidth(0.6)

        has_pos = bool(np.any(sel_v >= 0))
        has_neg = bool(np.any(sel_v < 0))
        if show_legend and has_pos and has_neg:
            handles = [
                mpatches.Patch(color=pos_color, label="Positive"),
                mpatches.Patch(color=neg_color, label="Negative"),
            ]
            ax.legend(
                handles=handles,
                loc="lower right",
                fontsize=7.0,
                frameon=True,
                facecolor="white",
                framealpha=0.90,
                edgecolor="none",
                handlelength=1.1,
                borderpad=0.28,
                labelspacing=0.25,
            )

        if title:
            ax.set_title(title, fontsize=9.0, fontweight="normal", pad=7, color="#111111")

        if out_path is not None:
            return _save_figure(fig, out_path, formats=formats, dpi=dpi)

    return fig


# ---------------------------------------------------------------------------
# Synthetic demo CLI
# ---------------------------------------------------------------------------
def _run_demo(out_dir: Path) -> None:
    matplotlib.use("Agg")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Standard 4x4 confusion matrix (1.0-col)
    cm4 = np.array([
        [182_400_000, 410_000, 2_850_000, 9_120_000],
        [190_000, 88_000, 112_000, 24_000],
        [1_650_000, 140_000, 2_980_000, 320_000],
        [9_800_000, 52_000, 480_000, 6_450_000],
    ])
    plot_confusion_matrix(cm4, ["N", "CA", "OA", "H"], out_dir / "demo_cm_4x4")

    # 2. Event-level 3x3 CM with masked (Spurious, Missed) cell & divider lines
    cm_ev = np.array([
        [14_200, 1_950, 8_400],
        [2_800, 41_500, 52_000],
        [16_300, 48_900, 0],
    ])
    stats = cm_metrics_summary(cm_ev, exclude_last_sentinel=True)
    plot_confusion_matrix(
        cm_ev,
        ["Apnea", "Hyp.", "Spurious"],
        out_dir / "demo_event_cm_3x3",
        x_labels=["Apnea", "Hyp.", "Missed"],
        mask_bottom_right=True,
        sentinel_divider=True,
    )

    # 3. 4-class ROC grid (2.0-col)
    t = np.linspace(0.0, 1.0, 200)
    roc_demo = {
        "Normal": {"fpr": t, "tpr": t ** 0.30, "auc": 0.82},
        "Central Apnea": {"fpr": t, "tpr": t ** 0.22, "auc": 0.85},
        "Obstructive Apnea": {"fpr": t, "tpr": t ** 0.08, "auc": 0.94},
        "Hypopnea": {"fpr": t, "tpr": t ** 0.36, "auc": 0.78},
    }
    plot_roc_curves(roc_demo, out_dir / "demo_roc_4class")

    # 4. 5-class PR grid (1.5-col centered 3+2)
    r = np.linspace(0.002, 1.0, 200)
    pr_demo = {
        "Normal": {"recall": r, "precision": np.clip(0.62 + 0.38 * (1 - r**1.6), 0.62, 1.0), "ap": 0.892, "prevalence": 0.613},
        "Central Apnea": {"recall": r, "precision": 0.002 + 0.14 * np.exp(-5.0 * r), "ap": 0.041, "prevalence": 0.0017},
        "Obstructive Apnea": {"recall": r, "precision": np.clip(0.02 + 0.58 * (1 - r**1.2), 0.02, 1.0), "ap": 0.354, "prevalence": 0.0192},
        "Hypopnea": {"recall": r, "precision": np.clip(0.07 + 0.44 * (1 - r)**1.5, 0.07, 1.0), "ap": 0.247, "prevalence": 0.0713},
        "SpO₂ Desat.": {"recall": r, "precision": np.clip(0.29 + 0.70 * (1 - r)**1.3, 0.29, 1.0), "ap": 0.601, "prevalence": 0.294},
    }
    plot_pr_curves(pr_demo, out_dir / "demo_pr_5class")

    # 5. Regression + Bland-Altman (1.5-col, R^2 only default)
    rng = np.random.default_rng(42)
    y_true = np.clip(rng.gamma(shape=1.6, scale=14.0, size=340), 0.5, 98.0)
    y_pred = np.clip(y_true + rng.normal(0.0, 3.2 + 0.14 * y_true), -1.5, 100.0)
    plot_regression_bland_altman(y_true, y_pred, out_dir / "demo_reg_ba_ahi", target_name="AHI", unit="events/h")

    # 6. Regression + Bland-Altman with long target name + dimensionless ratio (auto-wrap & 2-dec LoA)
    yt_r = np.clip(rng.beta(2.5, 2.0, size=300), 0.05, 0.98)
    yp_r = np.clip(yt_r + rng.normal(0.0, 0.075, size=300), 0.0, 1.0)
    plot_regression_bland_altman(
        yt_r, yp_r, out_dir / "demo_reg_ba_long_ratio",
        target_name="Obstructive–Central Apnea Ratio", unit="",
    )

    # 7. Diverging Top-20 Feature Importances (1.5-col)
    feats = [
        ("est_odi3", 8.62), ("pred_oa_rate", 5.98), ("pred_hyp_rate", 3.87),
        ("norm_sd", 2.71), ("desat_med", 2.45), ("hyp_med", -2.38),
        ("desat_q3", -2.26), ("norm_med", -2.24), ("oa_skew", -2.10),
        ("desat_skew", 1.94), ("hyp_skew", 1.83), ("hyp_q1", 1.79),
        ("hyp_cv", 1.71), ("pred_hyp_dur", -1.53), ("pred_ca_rate", 1.44),
        ("desat_q1", 1.41), ("oa_med", -1.33), ("hyp_q3", -1.29),
        ("desat_sd", -1.21), ("norm_q3", 1.20), ("race", 0.04),
    ]
    lmap = {
        "est_odi3": "Est. ODI3 (events/h)", "pred_oa_rate": "Pred. OA Rate",
        "pred_hyp_rate": "Pred. Hyp. Rate", "norm_sd": "Normal Prob. (SD)",
        "desat_med": "Desat. Prob. (Med.)", "hyp_med": "Hyp. Prob. (Med.)",
        "desat_q3": "Desat. Prob. (Q3)", "norm_med": "Normal Prob. (Med.)",
        "oa_skew": "OA Prob. (Skew)", "desat_skew": "Desat. Prob. (Skew)",
        "hyp_skew": "Hyp. Prob. (Skew)", "hyp_q1": "Hyp. Prob. (Q1)",
        "hyp_cv": "Hyp. Prob. (CV)", "pred_hyp_dur": "Pred. Hyp. Dur. (Mean)",
        "pred_ca_rate": "Pred. CA Rate", "desat_q1": "Desat. Prob. (Q1)",
        "oa_med": "OA Prob. (Med.)", "hyp_q3": "Hyp. Prob. (Q3)",
        "desat_sd": "Desat. Prob. (SD)", "norm_q3": "Normal Prob. (Q3)",
    }
    plot_feature_importances(
        [n for n, _ in feats], [v for _, v in feats],
        out_dir / "demo_feat_imp_top20",
        label_map=lmap, top_k=20,
    )

    print(f"Wrote 7 demo figures (PNG + PDF) to: {out_dir}")
    print(f"Demo event CM clinical metrics: acc={stats['accuracy']:.3f}, macro_f1={stats['macro_f1']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Publication-safe figure helper demo.")
    parser.add_argument("--demo", type=Path, required=True, help="Output directory for synthetic demo figures.")
    args = parser.parse_args()
    _run_demo(args.demo)


if __name__ == "__main__":
    main()
