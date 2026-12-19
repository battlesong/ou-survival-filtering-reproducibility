"""Journal figure styling helpers for Matplotlib data plots.

    from paper_figure_style import use_paper_style, figsize_mm, OI, panel_label, save_figure

Figures are laid out at their final print width in millimeters to avoid rescaling in LaTeX.
"""
import matplotlib.pyplot as plt

MM = 1 / 25.4
OI = {  # Okabe-Ito color-blind-safe palette; pair with distinct markers or line styles
    "blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73", "orange": "#E69F00",
    "sky": "#56B4E9", "purple": "#CC79A7", "black": "#000000",
}
GREY = {"dark": "#4D4D4D", "mid": "#8C8C8C", "light": "#C8C8C8", "faint": "#E6E6E6"}


def figsize_mm(w, h):
    return (w * MM, h * MM)


_PANEL_STYLE = {"sans": False}


def _register_heros():
    import glob
    from matplotlib import font_manager as fm
    for f in glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre/texgyreheros-*.otf") + glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheros-*.otf"):
        fm.fontManager.addfont(f)


def use_paper_style(family="serif"):
    """Configure Matplotlib defaults for serif (Times-like) or sans-serif publication figures."""
    if family not in {"sans", "serif"}:
        raise ValueError("family must be sans or serif")
    _PANEL_STYLE["sans"] = family == "sans"
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "Liberation Serif", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        # thin, dark-grey frame; ticks outside; only left/bottom spines
        "axes.linewidth": 0.6, "axes.edgecolor": "#333333", "axes.labelcolor": "#111111",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelpad": 2.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.pad": 2, "ytick.major.pad": 2,
        "xtick.color": "#333333", "ytick.color": "#333333",
        "lines.linewidth": 1.1, "lines.markersize": 3.6, "lines.markeredgewidth": 0.6,
        "legend.frameon": False, "legend.handlelength": 1.8, "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.3, "legend.labelspacing": 0.35,
        "patch.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.dpi": 300,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.02, "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.wspace": 0.06,
    })
    if family == "sans":
        _register_heros()
        from matplotlib import font_manager as fm
        available = {f.name for f in fm.fontManager.ttflist}
        font = next(x for x in ("TeX Gyre Heros", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans") if x in available)
        plt.rcParams.update({
            "font.family": "sans-serif", "font.sans-serif": [font],
            "mathtext.fontset": "custom", "mathtext.rm": font,
            "mathtext.it": font + ":italic", "mathtext.bf": font + ":bold",
        })
    return OI


def panel_label(ax, s, x=-0.02):
    """Place a bold (a)/(b) panel label aligned with the left edge of the axes."""
    if _PANEL_STYLE["sans"]:
        s = s.strip("()")
    ax.text(x, 1.04, s, transform=ax.transAxes, ha="right", va="bottom", fontweight="bold", fontsize=9.5)


def note_synthetic(fig, text="Synthetic example data"):
    if fig._suptitle is not None:
        raise ValueError("Reserve a separate line for the synthetic data label")
    fig.suptitle(text, x=0.99, ha="right", fontsize=7.5, color="#555555", style="italic")


def save_figure(fig, stem, formats=("pdf", "svg", "png")):
    for ext in formats:
        fig.savefig(f"{stem}.{ext}", dpi=220 if ext == "png" else None)
    print("[figure] saved " + ", ".join(f"{stem}.{e}" for e in formats))
