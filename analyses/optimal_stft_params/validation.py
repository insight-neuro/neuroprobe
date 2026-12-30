"""Rebuild S3 and S4 from the Lite validation folds (retrospective sweep).

From the repo root with ROOT_DIR_BRAINTREEBANK set, run each of the 72
recording/segment jobs once, then plot the complete grid:

    python -m analyses.optimal_stft_params.validation --shard 0  # 0 through 71
    python -m analyses.optimal_stft_params.validation

Use --folds PATH to plot an existing validation folds.csv without refitting.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterator, Protocol, cast

import numpy as np
import pandas as pd

from neuroprobe.config import NEUROPROBE_LITE_SUBJECT_TRIALS as RECORDINGS
from neuroprobe.config import NEUROPROBE_TASKS_MAPPING as TASKS

if TYPE_CHECKING:
    from neuroprobe.datasets import BrainTreebankSubjectTrialBenchmarkDataset
    from neuroprobe.train_test_splits import Fold

    class WindowSubset(Protocol):
        dataset: BrainTreebankSubjectTrialBenchmarkDataset

        def __iter__(self) -> Iterator[tuple[tuple[int, int], int]]: ...


SEGMENTS = [128, 256, 400, 512, 768, 1024]
OVERLAPS = [0., .25, .5, .75, .875]
CUTOFFS = list(range(50, 401, 50))
TARGETS = [f'btbank{s}_{t}' for s, t in RECORDINGS]
SHARDS = range(len(SEGMENTS) * len(TARGETS))
OUTPUT = Path('analyses/figures/v0.2')
CACHE = Path('data/stft_validation/v0.2')


def score_shard(index: int) -> Iterator[dict[str, object]]:
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    from examples.eval_utils import preprocess_stft, subset_electrodes
    from neuroprobe import (
        BrainTreebankSubject,
        generate_splits_cross_session,
        generate_splits_within_session,
    )

    segment_idx, recording = divmod(index, len(TARGETS))
    segment = SEGMENTS[segment_idx]
    subject_id, trial = RECORDINGS[recording]
    subject = BrainTreebankSubject(subject_id, cache=True, allow_corrupted=False, dtype=torch.float32)
    subset_electrodes(subject, lite=True)
    settings: list[tuple[str, Callable[..., list[Fold]], list[float], list[int]]] = [
        ('CrossSession', generate_splits_cross_session, OVERLAPS, [150]),
        ('WithinSession', generate_splits_within_session, [.75], CUTOFFS),
    ]
    for split, generate, overlaps, cuts in settings:
        # With one Lite donor, train and validation share the same recording.
        plans = {}
        sources = set()
        for task in TASKS:
            folds = generate(subject, trial, task, lite=True, binary_tasks=True, output_indices=True,
                             output_dict=False, start_neural_data_before_word_onset=0,
                             end_neural_data_after_word_onset=2048)
            for idx, fold in enumerate(folds):
                for part in ('train', 'val'):
                    subset = cast("WindowSubset", fold["train_dataset"] if part == "train" else fold["val_dataset"])
                    sources.add(subset.dataset.trial_id)
                    windows, labels = zip(*subset)
                    plans[task, idx, part] = np.asarray(windows)[:, 0], np.asarray(labels)
        source, = sources
        if (source == trial) != (split == 'WithinSession'):
            raise ValueError(f'Unexpected {split} source trial {source} for target {trial}')

        # Encode each distinct one-second window once per STFT setting.
        starts = np.unique(np.concatenate([x for x, _ in plans.values()]))
        signal = subject.get_all_electrode_data(source).unfold(1, 2048, 1)
        for overlap in overlaps:
            params = dict(stft=dict(nperseg=segment, poverlap=overlap, window='hann',
                                    min_frequency=0, max_frequency=max(cuts)))
            for j in range(0, len(starts), 16):
                batch = signal[:, starts[j:j + 16]].transpose(0, 1)
                features = preprocess_stft(batch, preprocess_parameters=params).numpy()
                if j == 0:
                    bank = np.empty((len(starts), *features.shape[1:]), dtype=np.float32)
                bank[j:j + len(features)] = features

            def rows(bank: np.ndarray, x: np.ndarray, n: int | np.integer) -> np.ndarray:
                return bank[np.searchsorted(starts, x), ..., :n].reshape(len(x), -1)

            for (task, idx, part), (train, y) in plans.items():
                if part != 'train':
                    continue
                val, truth = plans[task, idx, 'val']
                if np.intersect1d(train, val).size:
                    raise ValueError(f'Train/validation overlap for {task} fold {idx}')
                for cutoff in cuts:
                    n = np.count_nonzero(np.fft.rfftfreq(segment, 1 / 2048) <= cutoff)
                    scaler = StandardScaler(copy=False)
                    model = LogisticRegression(random_state=42, max_iter=10000, tol=1e-3)
                    model.fit(scaler.fit_transform(rows(bank, train, n)), y)
                    pred = model.predict_proba(scaler.transform(rows(bank, val, n)))[:, 1]
                    yield dict(split=split, nperseg=segment, overlap=overlap, max_hz=cutoff,
                               target=TARGETS[recording], task=task, fold=idx,
                               val_roc_auc=roc_auc_score(truth, pred))
            del bank
        del signal
        subject.clear_neural_data_cache()


def render(data: pd.DataFrame) -> None:
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    import seaborn as sns

    fm.fontManager.addfont('analyses/font_arial.ttf')
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 12})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for number, split, overlaps, cuts, ylabel in [
        (1, 'CrossSession', OVERLAPS, [150], 'Overlap'),
        (2, 'WithinSession', [.75], CUTOFFS, 'Max Frequency (Hz)'),
    ]:
        scores = data[data.split == split].set_index(
            ['target', 'task', 'overlap', 'max_hz', 'nperseg', 'fold']
        )['val_roc_auc']
        folds = 2 if split == 'WithinSession' else 1
        expected = pd.MultiIndex.from_product(
            [TARGETS, list(TASKS), overlaps, cuts, SEGMENTS, range(folds)])
        values = scores.reindex(expected).to_numpy()
        if len(scores) != len(expected) or not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f'Incomplete or invalid validation grid for {split}')
        # Fold means within recordings, then equal weight across recordings and tasks.
        means = values.reshape(len(TARGETS), len(TASKS), -1, len(SEGMENTS), folds).mean(-1).mean(0)
        ticks = [f'{p * 100:.1f}%' for p in overlaps] if number == 1 else cuts
        fig, axes = plt.subplots(3, 5, figsize=(18.4, 8.625))
        for i, (ax, title, grid) in enumerate(zip(axes.flat, ['Task Mean', *TASKS.values()],
                                                  [means.mean(0), *means])):
            sns.heatmap(grid, ax=ax, xticklabels=SEGMENTS, yticklabels=ticks, cmap='viridis',
                        vmin=max(.5, grid.min()), vmax=max(.55, grid.max()))
            box = dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5')
            ax.set_title(title, fontsize=12, pad=10, fontweight='bold', bbox=box if i == 0 else None)
            if i % 5 == 0:
                ax.set_ylabel(ylabel)
            if i >= 10:
                ax.set_xlabel('Samples per STFT segment')
        fig.tight_layout()
        fig.savefig(OUTPUT / f'optimal_stft_params_{number}.pdf')
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--shard', type=int, choices=SHARDS)
    mode.add_argument('--folds', type=Path)
    args = parser.parse_args()
    if args.shard is not None:
        CACHE.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(score_shard(args.shard)).to_csv(CACHE / f'{args.shard}.csv', index=False)
    else:
        paths = [args.folds] if args.folds else [CACHE / f'{i}.csv' for i in SHARDS]
        render(pd.concat(pd.read_csv(p, converters={'val_roc_auc': float}) for p in paths))
