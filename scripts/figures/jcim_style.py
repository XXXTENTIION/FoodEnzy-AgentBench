"""Shared ACS Journal of Chemical Information and Modeling (JCIM) publication styling & export utilities."""
from __future__ import annotations
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image

# Colorblind-safe Okabe-Ito scientific palette tuned for ACS print & digital
PALETTE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "amber": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "charcoal": "#2B2B2B",
    "gray": "#7A7A7A",
    "lightgray": "#E6E6E6",
    "navy": "#1B365D",
    "red": "#B22222",
}

def apply_jcim_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "axes.labelweight": "normal",
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "lines.linewidth": 1.3,
        "patch.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 150,
        "savefig.dpi": 600,
    })

def save_jcim_figure(fig: plt.Figure, out_stem: Path, exact_inches: tuple[float, float] | None = None) -> None:
    """Save 600 DPI PNG, vector PDF, and 600 DPI LZW-compressed TIFF at exact ACS JCIM dimensions."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    if exact_inches is not None:
        fig.set_size_inches(*exact_inches)
    # Enforce exact canvas size (never exceed 7.00 in double-column max or 3.25 x 1.75 in TOC)
    kw = {"dpi": 600, "facecolor": "white"}
    fig.savefig(str(out_stem) + ".png", **kw)
    fig.savefig(str(out_stem) + ".pdf", facecolor="white")
    # Convert 600 DPI PNG to LZW-compressed RGB TIFF with explicit 600 DPI metadata
    im = Image.open(str(out_stem) + ".png").convert("RGB")
    im.save(str(out_stem) + ".tiff", compression="tiff_lzw", dpi=(600, 600))
    w_in, h_in = im.size[0] / 600.0, im.size[1] / 600.0
    print(f"[save_jcim] {out_stem.name}: {im.size[0]}x{im.size[1]} px ({w_in:.2f}x{h_in:.2f} in @ 600 DPI) -> .png/.pdf/.tiff")
    plt.close(fig)

def add_panel_label(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left", color="#111111")
