#!/usr/bin/env python3
"""
plot_confmat_style.py

Plot one or more confusion matrix .npy files using the Nimbus Roman + viridis
style you provided.

Example:
  python3 plot_confmat_style.py confmat_binary.npy confmat_attack_only.npy \
      --labels Normal Attack --out all_cms.pdf --normalize --share-cbar
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
import os

# -----------------------
# Force Nimbus Roman everywhere (best-effort)
# -----------------------
plt.rcParams['font.family'] = 'Nimbus Roman'
plt.rcParams['font.serif'] = ['Nimbus Roman', 'Times New Roman', 'DejaVu Serif']


def single_plot(ax, cm, classes, title, normalize=False, cmap='viridis',
                annot_kws=None, vmax=None, vmin=None):

    if normalize:
        cm_display = cm.astype(float)
        row_sums = cm_display.sum(axis=1, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            cm_display = np.divide(cm_display, row_sums)
            cm_display = np.nan_to_num(cm_display)
        fmt = ".2f"
    else:
        cm_display = cm.astype(int)   # <-- keep integers when not normalizing
        fmt = "d"

    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=classes,
        yticklabels=classes,
        annot_kws=annot_kws or {'size': 12, 'fontfamily': 'Nimbus Roman'},
        cbar_kws={'label': ''},
        ax=ax,
        square=False,
        vmin=vmin,
        vmax=vmax,
        linewidths=0.5,
        linecolor='white'
    )

    ax.set_title(title, fontsize=16, fontweight='bold', fontfamily='Nimbus Roman', pad=12)
    ax.set_xlabel('Predicted label', fontsize=14, fontweight='bold', fontfamily='Nimbus Roman')
    ax.set_ylabel('True label', fontsize=14, fontweight='bold', fontfamily='Nimbus Roman')

    ax.set_xticks(np.arange(len(classes)) + 0.5)
    ax.set_yticks(np.arange(len(classes)) + 0.5)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.set_yticklabels(classes, rotation=0)

    for tick in ax.get_xticklabels():
        tick.set_fontname('Nimbus Roman')
        tick.set_fontsize(12)

    for tick in ax.get_yticklabels():
        tick.set_fontname('Nimbus Roman')
        tick.set_fontsize(12)

def load_cm(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    cm = np.load(path)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        # allow rectangular too (just in case), but warn
        print(f"Warning: loaded matrix {path} has shape {cm.shape}")
    return cm

def parse_labels(arg_labels, n):
    if arg_labels:
        # if user passed fewer/greater labels, try to adapt
        if len(arg_labels) == n:
            return arg_labels
        elif len(arg_labels) < n:
            # pad numeric labels for remaining
            extra = [str(i) for i in range(len(arg_labels), n)]
            return arg_labels + extra
        else:
            # truncate
            return arg_labels[:n]
    else:
        return [str(i) for i in range(n)]

def main():
    parser = argparse.ArgumentParser(description="Plot confusion matrix(es) with Nimbus Roman + viridis style.")
    parser.add_argument("cms", nargs="+", help="Paths to .npy confusion matrix files")
    parser.add_argument("--labels", nargs="+", help="Class labels (space separated). If omitted numeric labels are used.")
    parser.add_argument("--titles", nargs="+", help="Titles for each matrix (same order as cms).")
    parser.add_argument("--normalize", action="store_true", help="Normalize rows (true classes) and show fractions.")
    parser.add_argument("--out", default=None, help="Output file (png/pdf). If omitted, the plot is shown interactively.")
    parser.add_argument("--share-cbar", action="store_true", help="Use a shared colorbar scale across all matrices (recommended for comparison).")
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI when saving")
    args = parser.parse_args()

    cms = [load_cm(p) for p in args.cms]

    # determine classes from first CM (prefer square dimension)
    n = cms[0].shape[0]
    classes = parse_labels(args.labels, n)

    # prepare titles
    titles = args.titles if args.titles else [os.path.basename(p) for p in args.cms]
    # ensure length matches
    if len(titles) < len(cms):
        titles = titles + [os.path.basename(p) for p in args.cms[len(titles):]]

    # compute vmin/vmax for shared colorbar if requested
    vmin = None
    vmax = None
    if args.share_cbar:
        if args.normalize:
            # 0..1 range
            vmin, vmax = 0.0, 1.0
        else:
            all_max = max(np.max(cm.astype(float)) for cm in cms)
            vmin, vmax = 0.0, all_max

    # layout: choose rows/cols to fit
    m = len(cms)
    cols = min(2, m)
    rows = math.ceil(m/cols)
    figsize = (6*cols, 5*rows)

    fig, axes = plt.subplots(rows, cols, figsize=figsize, constrained_layout=False)
    # make axes iterable
    if m == 1:
        axes = np.array([axes])
    axes = np.array(axes).reshape(-1)

    annot_kws = {'size': 11, 'fontfamily': 'Nimbus Roman'}

    # plot each
    for i, (cm, title) in enumerate(zip(cms, titles)):
        ax = axes[i]
        # determine classes for this cm (if size differs)
        local_classes = parse_labels(args.labels, cm.shape[0])
        single_plot(ax, cm, local_classes, title, normalize=args.normalize, cmap='viridis', annot_kws=annot_kws, vmax=vmax, vmin=vmin)

    # turn off any unused axes
    for j in range(len(cms), len(axes)):
        axes[j].axis('off')

    # adjust layout and colorbar handling
    plt.tight_layout()

    # If share-cbar but multiple axes: add a single colorbar
    if args.share_cbar and len(cms) > 1:
        # create an axis for colorbar on the right
        from matplotlib import cm as mpl_cm
        import matplotlib as mpl
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
        # use same colormap
        norm = mpl.colors.Normalize(vmin=(vmin if vmin is not None else 0.0), vmax=(vmax if vmax is not None else max(np.max(cm) for cm in cms)))
        cb = mpl.colorbar.ColorbarBase(cbar_ax, cmap=mpl_cm.get_cmap('viridis'), norm=norm)
        cbar_ax.yaxis.set_tick_params(labelsize=12)
        for label in cbar_ax.get_yticklabels():
            label.set_fontname('Nimbus Roman')
        cbar_ax.set_ylabel('', fontfamily='Nimbus Roman')

    if args.out:
        plt.savefig(args.out, dpi=args.dpi, bbox_inches='tight')
        print(f"Saved figure to {args.out}")
    else:
        plt.show()

if __name__ == "__main__":
    main()
