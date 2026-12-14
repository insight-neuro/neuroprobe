import json
import os
import shutil

import pytest

os.environ.setdefault("ROOT_DIR_BRAINTREEBANK", "/tmp")


@pytest.fixture
def subject(tmp_path, monkeypatch):
    """Real subject/dataset path using small H5 and annotation files."""
    import h5py
    import numpy as np
    import pandas as pd
    import neuroprobe.braintreebank_subject as subject_module
    import neuroprobe.datasets as dataset_module
    from neuroprobe import BrainTreebankSubject

    for directory in (
        "localization/sub_1",
        "electrode_labels/sub_1",
        "transcripts/movie",
        "alignment",
    ):
        (tmp_path / directory).mkdir(parents=True)
    pd.DataFrame({"Electrode": ["A1", "A2"]}).to_csv(
        tmp_path / "localization/sub_1/depth-wm.csv", index=False
    )
    pd.DataFrame(
        dict(
            Subject=["sub_1"] * 2, Electrode=["A1", "A2"], X=[1, 2], Y=[3, 4], Z=[5, 6]
        )
    ).to_csv(tmp_path / "localization/elec_coords_full.csv", index=False)
    (tmp_path / "electrode_labels/sub_1/electrode_labels.json").write_text(
        json.dumps(["A1", "A2"])
    )
    with h5py.File(tmp_path / "sub_1_trial001.h5", "w") as handle:
        for channel in range(2):
            handle.create_dataset(
                f"data/electrode_{channel}",
                data=np.arange(100 * 2048, dtype=np.float32) + channel,
            )
    starts = np.arange(0.1, 99.9, 0.5)
    words = pd.DataFrame(
        dict(
            start=starts,
            end=starts + 0.2,
            est_idx=(starts * 2048).astype(int),
            original_index=np.arange(len(starts)),
            is_onset=np.arange(len(starts)) % 2,
            rms=np.arange(len(starts), dtype=float),
            face_num=np.arange(len(starts)) % 3,
        )
    )
    words.to_csv(tmp_path / "alignment/subject1_trial1_words_df.csv", index=False)
    negatives = np.arange(0.3, 99.9, 0.8)
    pd.DataFrame(dict(est_idx=(negatives * 2048).astype(int))).to_csv(
        tmp_path / "alignment/subject1_trial1_nonverbal_df.csv", index=False
    )
    words.to_csv(tmp_path / "transcripts/movie/features.csv")
    monkeypatch.setattr(subject_module, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(dataset_module, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(
        dataset_module, "SAVE_SUBJECT_TRIAL_DF_DIR", str(tmp_path / "alignment")
    )
    monkeypatch.setitem(
        dataset_module.BRAINTREEBANK_SUBJECT_TRIAL_MOVIE_NAME_MAPPING,
        "btbank1_1",
        "movie",
    )
    monkeypatch.setitem(
        dataset_module.NEUROPROBE_LITE_ELECTRODES, "btbank1", ["A1", "A2"]
    )
    monkeypatch.setitem(dataset_module.NEUROPROBE_NANO_ELECTRODES, "btbank1", ["A1"])
    obj = BrainTreebankSubject(1, allow_corrupted=True, cache=True)
    yield obj
    for handle in obj.h5_files.values():
        handle.close()


@pytest.fixture
def cross_subjects(subject, tmp_path, monkeypatch):
    """A Lite target plus another session and the default cross-subject donor."""
    import pandas as pd
    import neuroprobe.datasets as dataset_module
    from neuroprobe import BrainTreebankSubject

    for directory in ("localization", "electrode_labels"):
        shutil.copytree(tmp_path / directory / "sub_1", tmp_path / directory / "sub_2")
    coords = tmp_path / "localization/elec_coords_full.csv"
    frame = pd.read_csv(coords)
    pd.concat([frame, frame.assign(Subject="sub_2")]).to_csv(coords, index=False)
    for sid, trial in [(1, 2), (2, 4)]:
        shutil.copyfile(
            tmp_path / "sub_1_trial001.h5", tmp_path / f"sub_{sid}_trial{trial:03}.h5"
        )
        for kind in ("words", "nonverbal"):
            source = tmp_path / f"alignment/subject1_trial1_{kind}_df.csv"
            # Keep donor windows away from the recording edges.
            rows = pd.read_csv(source)
            rows[rows.est_idx.between(2 * 2048, 98 * 2048)].to_csv(
                source.with_name(f"subject{sid}_trial{trial}_{kind}_df.csv"),
                index=False,
            )
        monkeypatch.setitem(
            dataset_module.BRAINTREEBANK_SUBJECT_TRIAL_MOVIE_NAME_MAPPING,
            f"btbank{sid}_{trial}",
            "movie",
        )
    monkeypatch.setitem(
        dataset_module.NEUROPROBE_LITE_ELECTRODES, "btbank2", ["A1", "A2"]
    )
    monkeypatch.setitem(dataset_module.NEUROPROBE_NANO_ELECTRODES, "btbank2", ["A1"])
    donor = BrainTreebankSubject(2, allow_corrupted=True, cache=True)
    return {1: subject, 2: donor}
