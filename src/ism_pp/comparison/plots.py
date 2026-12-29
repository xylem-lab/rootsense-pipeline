"""Scatter figure of satellite against in situ site values."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLORS = {"1km": "#e08214", "3km": "#2166ac", "200m": "#1b7837"}
MARKERS = {"1km": "s", "3km": "h", "200m": "o"}


def plot_scatter(matchups: pd.DataFrame, metrics: pd.DataFrame, path: Path | str) -> Path:
    """One panel per site and resolution. Open markers are not recommended by the product."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    path = Path(path)
    data = matchups[
        (matchups["level"] == "site")
        & matchups["satellite_sm"].notna()
        & matchups["insitu_sm"].notna()
    ]
    if data.empty:
        raise ValueError("No valid site match-ups to plot")
    sites = list(dict.fromkeys(data["site_id"]))
    resolutions = list(dict.fromkeys(data["resolution"]))
    product = str(data["product"].iloc[0])

    fig, axes = plt.subplots(
        len(sites),
        len(resolutions),
        figsize=(5 * len(resolutions), 4.1 * len(sites)),
        squeeze=False,
        constrained_layout=True,
    )
    for i, site in enumerate(sites):
        for j, resolution in enumerate(resolutions):
            ax = axes[i, j]
            panel = data[(data["site_id"] == site) & (data["resolution"] == resolution)]
            ax.set_title(f"{site} - {resolution}")
            if panel.empty:
                ax.text(0.5, 0.5, "No valid match-ups", ha="center", va="center")
                ax.set_axis_off()
                continue
            values = np.concatenate([panel["insitu_sm"], panel["satellite_sm"]])
            lower = max(0.0, float(np.nanmin(values)) - 0.03)
            upper = min(1.0, float(np.nanmax(values)) + 0.03)
            upper = max(upper, lower + 0.1)
            ax.plot([lower, upper], [lower, upper], color="0.55", lw=1, ls="--")
            color = COLORS.get(resolution, "#4d4d4d")
            marker = MARKERS.get(resolution, "o")
            recommended = panel["recommended"].fillna(False).astype(bool)
            ax.scatter(
                panel.loc[recommended, "insitu_sm"],
                panel.loc[recommended, "satellite_sm"],
                color=color,
                marker=marker,
                s=42,
                alpha=0.8,
            )
            ax.scatter(
                panel.loc[~recommended, "insitu_sm"],
                panel.loc[~recommended, "satellite_sm"],
                facecolors="none",
                edgecolors=color,
                marker=marker,
                s=54,
                linewidths=1.3,
            )
            stat = metrics[
                (metrics["quality_scope"] == "all")
                & (metrics["level"] == "site")
                & (metrics["site_id"] == site)
                & (metrics["resolution"] == resolution)
            ]
            if not stat.empty:
                s = stat.iloc[0]
                # Put the statistics in whichever corner (upper left or lower right) has fewer points.
                x = (panel["insitu_sm"] - lower) / (upper - lower)
                y = (panel["satellite_sm"] - lower) / (upper - lower)
                upper_left = int(((x < 0.45) & (y > 0.6)).sum())
                lower_right = int(((x > 0.55) & (y < 0.4)).sum())
                corner = (0.03, 0.97, "left", "top") if upper_left <= lower_right else (0.97, 0.03, "right", "bottom")
                ax.text(
                    corner[0],
                    corner[1],
                    f"n = {int(s.n)}\nR = {s.r:.2f}\nubRMSD = {s.ubrmsd:.3f}\nbias = {s.bias:+.3f}",
                    transform=ax.transAxes,
                    ha=corner[2],
                    va=corner[3],
                    fontsize=8.5,
                    bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.85},
                )
            ax.set_xlim(lower, upper)
            ax.set_ylim(lower, upper)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("In situ soil moisture (m$^3$ m$^{-3}$)")
            ax.set_ylabel(f"{product} soil moisture (m$^3$ m$^{{-3}}$)")
            ax.grid(alpha=0.2)
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color="0.35", linestyle="none", label="Recommended"),
            Line2D(
                [0],
                [0],
                marker="o",
                color="0.35",
                markerfacecolor="none",
                linestyle="none",
                label="Not recommended or no flag",
            ),
        ],
        loc="outside lower center",
        ncol=2,
        fontsize=9,
        frameon=False,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return path
