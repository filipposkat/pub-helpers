# pub_figures

Project-agnostic, single-file Python helpers for **publication-safe confusion matrices, ROC/PR curve grids, Regression + Bland–Altman pairs, and diverging Top-K feature importance bar charts**.

Only depends on `numpy` and `matplotlib`.

## Design Standards

| Property | Value |
| --- | --- |
| **Column widths** | `3.45 in` (1.0-col, 87.6 mm) · `5.25 in` (1.5-col, 133.4 mm) · `7.00 in` (2.0-col, 177.8 mm) |
| **Exact dimensions** | Saved with `bbox_inches=None` so PNG and PDF sizes match identically |
| **Fonts** | `["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]` (`pdf.fonttype=42`, `ps.fonttype=42`, no Type 3) |
| **Font sizes (1:1 print)** | CMs: `8.5 pt` axes, `8.0 pt` ticks, `8.0/7.0 pt` cells (`<=4×4`), `7.5/6.5 pt` cells (`5×5`) · Curves: `8.5 pt` titles/axes, `7.5 pt` ticks, `7.0 pt` legend |
| **Titles** | Off by default (`title=None`) so Word-embedded PNGs and production vector PDFs stay identical |
| **Contrast & color** | Sequential `Blues` anchored to `[0, 1]` with WCAG 2.1 luminance-selected cell text (`#FFFFFF` / `#1A1A1A`) |
| **Export** | `400 dpi` PNG + vector PDF (Type 42 CID TrueType) |

## Installation

```bash
# Editable local install
pip install -e .

# Or directly from GitHub
pip install git+https://github.com/filipposkat/pub-helpers.git
```

Or simply drop `pub_figures.py` into any project (only depends on `numpy` and `matplotlib`).

## Quick Usage

### 1. Confusion Matrix (Standard & Event-Level)

```python
import numpy as np
from pub_figures import plot_confusion_matrix, cm_metrics_summary

# Standard 4x4 row-normalized confusion matrix (1.0-col, 3.45 in)
plot_confusion_matrix(
    cm,
    labels=["N", "CA", "OA", "H"],
    out_path="figs/cm_4class",  # writes .png and .pdf
)

# Event-level CM with Spurious/Missed sentinel row & column
stats = cm_metrics_summary(event_cm, exclude_last_sentinel=True)
print(f"Acc={stats['accuracy']*100:.2f}%, Macro F1={stats['macro_f1']*100:.2f}%")

plot_confusion_matrix(
    event_cm,
    labels=["Apnea", "Hyp.", "Spurious"],
    x_labels=["Apnea", "Hyp.", "Missed"],
    out_path="figs/event_cm_3x3",
    mask_bottom_right=True,
    sentinel_divider=True,
)
```

### 2. ROC & Precision–Recall Curve Grids

```python
from pub_figures import plot_roc_curves, plot_pr_curves

# Automatically picks 1.0-col (1–2), 1.5-col (3, or centered 3+2 / 3+3), or 2.0-col (4+)
plot_roc_curves(
    {
        "Normal": {"fpr": fpr_n, "tpr": tpr_n, "auc": 0.819},
        "Obstructive Apnea": {"fpr": fpr_oa, "tpr": tpr_oa},  # AUC auto-computed if omitted
    },
    out_path="figs/roc",
)

plot_pr_curves(
    {
        "Normal": {"recall": r_n, "precision": p_n, "ap": 0.975, "prevalence": 0.908},
        "Apnea": {"recall": r_a, "precision": p_a, "ap": 0.358, "prevalence": 0.0209},
        "Hypopnea": {"recall": r_h, "precision": p_h, "ap": 0.247, "prevalence": 0.0713},
    },
    out_path="figs/pr",
)
```

### 3. Regression + Bland–Altman Pair

```python
from pub_figures import plot_regression_bland_altman

# Default: 1.5-col (5.25 in), R²-only legend, sample SD (ddof=1), labeled Bias & ±1.96 SD
plot_regression_bland_altman(
    y_true,
    y_pred,
    out_path="figs/ahi_reg_ba",
    target_name="AHI",        # leave "" for generic "Predicted" / "True"
    unit="events/h",          # leave "" for dimensionless ratios
    # r2_ci=(0.78, 0.87),     # optional bootstrap 95% CI
    # extra_metrics=("mae",), # optional extra entries ("mae", "rmse")
    # panel_labels=("(a)", "(b)"),
)
```

### 4. Diverging Top-K Feature Importances

```python
from pub_figures import plot_feature_importances

plot_feature_importances(
    feature_names,
    coefficients,
    out_path="figs/feat_imp",
    top_k=15,                 # default 15 (None keeps all)
    label_map=readable_names, # optional dict: raw_col -> display label
    width_in=3.45,            # 1.0-col default (use 5.25 for 1.5-col Top-20)
)
```

### 5. With `scikit-learn`

```python
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score
from pub_figures import plot_confusion_matrix, plot_roc_curves, plot_pr_curves

cm = confusion_matrix(y_true, y_pred)
plot_confusion_matrix(cm, class_names, "figs/cm")

fpr, tpr, _ = roc_curve(y_true_bin, y_score)
prec, rec, _ = precision_recall_curve(y_true_bin, y_score)
plot_roc_curves({"Positive": {"fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr)}}, "figs/roc")
plot_pr_curves(
    {
        "Positive": {
            "recall": rec,
            "precision": prec,
            "ap": average_precision_score(y_true_bin, y_score),
            "prevalence": float(y_true_bin.mean()),
        }
    },
    "figs/pr",
)
```

## Self-Test Demo

```bash
python pub_figures.py --demo ./demo_out
```
