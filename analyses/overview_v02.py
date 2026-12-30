"""Rebuild the overview with Matplotlib and pdfLaTeX, using the original schematic.

    python analyses/overview_v02.py /path/to/neuroprobe-paper/paper/fig/overview_figure.png ne_110m_land.geojson

Natural Earth 1:110m land (public domain):
https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import get_font_names
from matplotlib.patches import Polygon

# Campus centers (longitude, latitude) and marker offsets in PDF points.
# December 2026 snapshot. One location per institution, including developers.
CAMPUSES = [
    # Original paper (2509.21671) and v0.1 leaderboard
    (-118.125, 34.138, -1, 2.25),  # Caltech
    (-71.094, 42.360, 0.8, 4.8),  # MIT
    (-73.963, 40.808, 4.9, -1.7),  # Columbia
    (8.548, 47.376, 0, 0),  # ETH Zürich
    (-86.915, 40.424, -3.2, 1.1),  # Purdue (#20)
    # DIVER-1 (2512.19097), MAPA (2609.13507), MATCHA (2612.39699),
    # iMINDBench (2609.18104) and the Brainsets integration (brainsets #79)
    (126.952, 37.460, 0, 0),  # Seoul National University
    (-72.88, 40.87, 5.5, 2.2),  # Brookhaven
    (-78.939, 36.001, -1.9, -3.75),  # Duke
    (-118.285, 34.022, -1.6, -2.1),  # USC
    (-79.943, 40.443, -2.2, 4.5),  # Carnegie Mellon
    (-75.194, 39.953, 2, -4.4),  # Penn
    # Neuroprobe Lite benchmark audit (ampladder, doi:10.5281/zenodo.23113593)
    (-101.875, 33.585, 0, 0),  # Texas Tech
]


HEIGHT = 309 * 949 / 3143


@plt.rc_context({'pdf.fonttype': 42, 'path.simplify': False})  # type: ignore[operator]  # Also a ContextDecorator.
def map_panel(land: Sequence[Mapping[str, Any]], output: Path) -> None:
    center = (537 - 280.5) * 309 / 1779 - 3.5

    def project(lon: np.ndarray, lat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return 1.5 + (lon + 169.6) * 101 / 361.2, center - 26.5 + (lat + 56) * 53 / 140

    fig = plt.figure(figsize=(104 / 72, HEIGHT / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 104), ylim=(0, HEIGHT))
    ax.set_axis_off()
    for feature in land:
        if feature["bbox"][3] < -57:
            continue
        lon, lat = np.array(feature["geometry"]["coordinates"][0]).T
        # Wrap the coast at the Pacific edge.
        for shift in ([0, 360] if lon.min() < -169 else [0]):
            xy = np.c_[project(lon + shift, lat)]
            ax.add_patch(Polygon(xy, fc="#c2cbd7", ec="none"))
    lon, lat, dx, dy = np.array(CAMPUSES).T
    x, y = project(lon, lat)
    ax.plot([x, x + dx], [y, y + dy], color="#273f73", lw=0.38, solid_capstyle="round")
    ax.scatter(x + dx, y + dy, s=7.6, ec="white", lw=0.3, fc="#2f498d", zorder=3)
    ax.text(52, center + 34.5, "Community adoption", ha="center", va="center",
            fontsize=7.45, fontfamily="Arial" if "Arial" in get_font_names() else "DejaVu Sans")
    fig.savefig(output, transparent=True)
    plt.close(fig)


def ellipses() -> str:
    # Six ellipses in the reference schematic's 1778.4-unit coordinate system.
    centers = [(x, y + d) for x, y in [(287.3, 288.1), (574.2, 288.1),
               (931.8, 288.1), (1226, 282.4)] for d in (-25.7, 0, 25.7)]
    centers += [(x, y) for x in (701.8, 727.3, 753) for y in (152.5, 414.4)]
    return "\n".join(r"\dotat{%f}{%f}%%" % (x * 309 / 1778.4 - 309, HEIGHT - y * 309 / 1778.4)
                     for x, y in centers)


# Replace the original ellipsis dots with smaller ones and reuse the schematic's
# own arrow. The viewport uses the original PNG's natural size in big points.
LAYOUT = r"""
\documentclass{article}
\usepackage{graphicx}
\usepackage[paperwidth=421.50607bp,paperheight=93.34971bp,margin=0pt]{geometry}
\pagestyle{empty}
\newcommand{\dotat}[2]{\pdfliteral{q 1 0 0 1 #1 #2 cm 1 g -1.96 -1.96 3.92 3.92 re f
0 g .88 0 m .88 .486 .486 .88 0 .88 c -.486 .88 -.88 .486 -.88 0 c
-.88 -.486 -.486 -.88 0 -.88 c .486 -.88 .88 -.486 .88 0 c f Q}}
\begin{document}
\noindent\includegraphics[width=309bp]{original.png}%
DOTS
\hspace{1.1bp}%
\raisebox{40.47049bp}{\includegraphics[viewport=560.96848 98.7949 599.55361 119.1475,
clip,width=15.80607bp]{original.png}}%
\hspace{-8.4bp}%
\includegraphics[width=103.99bp]{map.pdf}%
\end{document}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schematic", type=Path)
    parser.add_argument("land", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.schematic.read_bytes()).hexdigest()
    if digest != "61b017aadbf8497dfebef8561dd7f8696cfc0a7b5adf87b14eec092a31939328":
        parser.error("Use the original overview_figure.png from neuroprobe-paper at 186316a.")
    out = Path(__file__).parent / "figures/v0.2/overview_figure.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copyfile(args.schematic, work / "original.png")
        map_panel(json.loads(args.land.read_text())["features"], work / "map.pdf")
        (work / "overview.tex").write_text(LAYOUT.replace("DOTS", ellipses()))
        subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "overview.tex"],
                       cwd=work, check=True)
        shutil.copyfile(work / "overview.pdf", out)


if __name__ == "__main__":
    main()
