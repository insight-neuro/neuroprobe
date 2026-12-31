"""Regenerate the v0.2 paper figures and tables from the repository root.

    python analyses/leaderboard_v02.py

The outputs go to analyses/figures/v0.2. Each split JSON includes full and
held-out target means. Rank correlations use the unrounded scores.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import (
    Callable,
    List,
    Mapping,
    Sequence,
    Set,
)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

# BrainBERT Table 4 and PopT Table 6. Match subject/movie pairs to Lite IDs,
# since the published subject numbering varies. Only filter test recordings.
HELD_OUT_TARGETS = {"btbank1_1", "btbank3_0", "btbank4_0", "btbank7_0", "btbank10_0"}
V02_MARKED_MODELS = {
    "Population Transformer (global z-scoring)",
    "PopulationTransformer (off-the-shelf; per-window STFT z-scoring)",
    "BrainBERT (frozen; off-the-shelf; per-window STFT z-scoring)",
}

# The paper compares a fixed set of reruns. The six-band Ridge rerun is an
# independent implementation whose equivalence to the submission is unverified.
COLORS = {
    "MAPA+DIVER-1 ensemble": "#433057",
    "MAPA": "#F6AF38",
    "DIVER-1_0.1s_tiny_frozen": "#3089CD",
    "Population Transformer (global z-scoring)": "#77502B",
    "DIVER-1_0.1s_tiny": "#164996",
    "Linear (Laplacian re-referencing + spectrogram)": "#96A3B2",
    "MLP_Laplacian_rereferencing_spectrogram": "#C13C70",
    "CNN_Laplacian_rereferencing_spectrogram": "#FE997F",
    "Linear (spectrogram)": "#535C65",
    "Linear (raw voltage)": "#CED5DB",
    "BrainBERT (frozen; off-the-shelf; per-window STFT z-scoring)": "#8453B8",
    "BrainBERT (untrained; frozen; off-the-shelf; per-window STFT z-scoring)": "#C9ABEE",
    "GLIS-GNN (ST-GCN, Functional Graph)": "#00827E",
    "PopulationTransformer (off-the-shelf; per-window STFT z-scoring)": "#CC8455"
}


def plot_tasks(
    models: Sequence[Mapping[str, str]],
    tasks: Mapping[str, str],
    data: Mapping[str, Mapping[str, Mapping[str, float]]],
    display_name: Callable[[str], str],
) -> Figure:
    """Give the task mean one of the fifteen panels and keep bar order fixed."""
    names = [m['name'] for m in models]
    colors = [COLORS[name] for name in names]
    labels = {'Overall': 'Task Mean', **tasks}
    width, height = 842.4, 726  # points
    panel = (width - 49 - 5 - 4 * 32) / 5
    fig = plt.figure(figsize=(width / 72, height / 72))
    for i, (task, title) in enumerate(labels.items()):
        row, col = divmod(i, 5)
        ax = fig.add_axes(((49 + (panel + 32) * col) / width, 1 - (36 + row * 176 + 137) / height,
                           panel / width, 137 / height))
        stats = [data[task][name] for name in names]
        means = np.array([s['mean'] for s in stats])
        errors = np.array([s['sem'] for s in stats])
        low, high = (0.4925, 0.71) if task == 'Overall' else (0.48, 0.95)
        ax.set_ylim(min(low, min(means - errors) - .003), max(high, max(means + errors) + .003))
        ax.set_xlim(-.85, len(names) - .18)
        ax.bar(range(len(names)), means, 1, color=colors, yerr=errors,
               error_kw=dict(ecolor='black', elinewidth=1.1, capsize=3.1, capthick=1.05))
        ax.set_yticks([.5, .6, .7] if i == 0 else [.5, .6, .7, .8, .9])
        ax.set_xticks([])
        ax.tick_params(axis='y', labelsize=11.7, length=3.2, pad=3.2)
        if col == 0:
            ax.set_ylabel('AUROC', fontsize=12.6, labelpad=4)
        ax.spines[['top', 'right']].set_visible(False)
        ax.axhline(.5, color='black', linestyle='--', alpha=.53, lw=1.4)
        box = dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.38', linewidth=1.1)
        ax.set_title(title, fontsize=13.1, pad=10.5, bbox=box if i == 0 else None)

    handles: List[Artist] = [Patch(facecolor=c) for c in colors]
    handles.append(Line2D([], [], color='black', linestyle='--', alpha=.53, lw=1.4))
    fig.text(.5, 1 - 546 / height, 'Model', fontsize=13.2, weight='bold', ha='center', va='top')
    fig.legend(handles, [display_name(name) for name in names] + ['Chance'],
               ncol=2, loc='upper center', bbox_to_anchor=(.5, 1 - 568 / height),
               fontsize=12.8, frameon=False, borderaxespad=0, borderpad=0,
               columnspacing=3.3, labelspacing=.53, handlelength=2, handletextpad=.58)
    return fig


# Illustrative amplitudes from the paper schematic. Movie A is the same
# waveform on both rows of the within-session example. Only the mask changes.
MOVIE_A = [2, 4, 5, 8, 16, 23, 30, 34, 36, 38, 40, 42, 39, 35, 30, 22, 15, 8, 3, 4, 8,
           15, 28, 34, 32, 26, 18, 13, 8, 4, 6, 13, 22, 31, 34, 29, 22, 16, 10, 6, 4, 3]
MOVIE_B = [4, 7, 16, 31, 48, 45, 36, 25, 14, 7, 5, 10, 20, 35, 39, 31, 20, 10, 5, 7,
           14, 25, 36, 42, 38, 30, 20, 12, 6, 5, 11, 22, 37, 50, 45, 32, 20, 12, 7, 4]


def split_diagram(fig: Figure, axes: Sequence[Axes]) -> None:
    """Draw one train/test example over each chart, keeping the original plot area."""
    for ax in axes:
        ax.set_title('')
    w, h = fig.get_size_inches()
    # Positions and font sizes below are in paper points at a width of 395 pt.
    bounds = fig.get_tightbbox()
    scale = bounds.width / 395
    top = axes[0].get_position().y1 + 7 * scale / h
    header = fig.add_axes((bounds.x0 / w, top, bounds.width / w, 58.5 * scale / h),
                          xlim=(0, 395), ylim=(58.5, 0))
    header.axis('off')
    size = scale * 72
    for i, (ax, title) in enumerate(zip(axes, ['Within-Session', 'Cross-Session', 'Cross-Subject'])):
        x = (w * (ax.get_position().x0 + ax.get_position().width / 2) - bounds.x0) / scale
        header.text(x, 10.3, title, ha='center', weight='bold', fontsize=9.5 * size)
        for test, y, baseline in [(False, 31.4, 23.35), (True, 44.5, 57.1)]:
            new_subject = test and i == 2
            movie_b = test and i > 0
            header.add_patch(FancyBboxPatch(
                (x - 33, baseline - 6.4), 35, 8.1, boxstyle='round,pad=0,rounding_size=1.35',
                facecolor='#263446' if new_subject else '#E9EDF1', edgecolor='none'))
            header.text(x - 15.5, baseline, 'Subject 2' if new_subject else 'Subject 1',
                        ha='center', weight='bold', fontsize=6.95 * size,
                        color='white' if new_subject else '#263446')
            header.text(x + 5.7, baseline, 'Movie B' if movie_b else 'Movie A',
                        color='#934409' if movie_b else '#215682', fontsize=7.36 * size)
            if i == 0:
                header.text(x - 42, y, 'Test' if test else 'Train', ha='right', va='center',
                            fontsize=6.54 * size, color='#303842')
            left = x if i == 0 and test else x - 38
            header.add_patch(Rectangle((left, y - 4.8), 38 if i == 0 else 76, 9.6,
                                       facecolor='#FFDCB4' if movie_b else '#C6DEF4', edgecolor='none'))
            amplitudes = MOVIE_B if movie_b else MOVIE_A
            for center, amplitude in zip(np.linspace(x - 36.5, x + 36.5, len(amplitudes)), amplitudes):
                dy = amplitude * .082
                header.add_patch(FancyBboxPatch(
                    (center - .5, y - dy), 1, 2 * dy, boxstyle='round,pad=0,rounding_size=.15',
                    facecolor='#202833', edgecolor='none'))


def paper_models(split: str) -> Set[str]:
    models = set(COLORS)
    if split != 'WithinSession':
        models.remove('DIVER-1_0.1s_tiny')  # Fine-tuned DIVER has no transfer results.
    return models


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    for split in ('WithinSession', 'CrossSession', 'CrossSubject'):
        subprocess.run([sys.executable, 'analyses/neuroprobe_generate_figure_from_leaderboard_results.py',
                        '--paper-v02', '--split_type', split], cwd=root, check=True)
    subprocess.run([sys.executable, 'analyses/neuroprobe_generate_figure_overall_splits_from_leaderboard_results.py',
                    '--paper-v02'], cwd=root, check=True)
