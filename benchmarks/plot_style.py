"""Zero-boilerplate matplotlib styling and export helpers for portfolio charts."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def apply_portfolio_style() -> None:
    """Apply clean, high-contrast styling suited for GitHub README embeds."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "axes.titlecolor": "#ffffff",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.color": "#30363d",
            "grid.linestyle": "--",
            "grid.alpha": 0.6,
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9",
            "text.color": "#e6edf3",
            "legend.facecolor": "#161b22",
            "legend.edgecolor": "#30363d",
            "lines.linewidth": 2.0,
        }
    )


def save_figure(fig: Any, filename: str) -> Path:
    """Save a matplotlib figure cleanly into the repository's assets/ directory."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ASSETS_DIR / filename
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
