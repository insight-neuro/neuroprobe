"""Regression tests for the same static-site generator used after submission merges."""

import json
import re
import shutil
from pathlib import Path

import pytest

from website.parse_leaderboard_results import LeaderboardParser, SPLITS, author_cell, check_version


ROOT = Path(__file__).resolve().parents[1]
TASKS = (
    "onset speech word_index word_gap gpt2_surprisal word_head_pos word_part_speech "
    "word_length volume delta_volume pitch global_flow local_flow frame_brightness face_num"
).split()


@pytest.fixture
def site(tmp_path):
    shutil.copy(ROOT / "website/index.html", tmp_path)
    return tmp_path / "index.html"


def add_model(root, folder, split, score, url="", version="0.1.8"):
    path = root / ("v0.2" if version.startswith("0.2.") else "v0.1") / folder
    (path / split).mkdir(parents=True)
    meta = {
        "model_name": "Same <model> & name",
        "author": folder,
        "organization": "A & B",
        "organization_url": url,
        "timestamp": 86400,
        "neuroprobe_version": version,
    }
    tasks = TASKS
    if path.parent.name == "v0.2":
        tasks = TASKS[:-3] + ["delta_frame_brightness", "face_num"]
    (path / "metadata.json").write_text(json.dumps(meta))
    # Different scores per task, created in reverse order to catch positional mapping.
    for i, task in reversed(list(enumerate(tasks))):
        folds = [{"test_roc_auc": score + i / 1000 + delta} for delta in (-0.01, 0.01)]
        population = {
            "one_second_after_onset": {"folds": folds},
            "other": {"folds": [{"test_roc_auc": 0.0}]},
        }
        data = {"evaluation_results": {"session": {"population": population}}}
        (path / split / f"population_{task}.json").write_text(json.dumps(data))


def test_new_submission_rebuilds_only_its_split(site):
    root = site.parent / "submissions"
    add_model(root, "first", SPLITS[0], 0.6, "example.org")
    add_model(root, "other", SPLITS[1], 0.5)
    parser = LeaderboardParser(root, site.parent)
    parser.run()
    before = site.read_text()
    add_model(root, "second", SPLITS[0], 0.8, "https://github.com/second")
    parser.run()
    page = site.read_text()
    assert page.split("<!-- END population_within_session -->")[1] == before.split(
        "<!-- END population_within_session -->"
    )[1]
    assert re.findall(r'data-task="(\w+)"', page.split("<template")[0]) == TASKS
    assert page.count('class="data"') == 3
    assert page.count("Same &lt;model&gt; &amp; name") == 3
    assert "1970-01-02" in page
    assert page.index(">second</a>") < page.index(">first ")
    assert 'href="https://example.org"' in page
    assert 'href="https://github.com/second"' in page
    assert re.findall(r'class="total">([\d.]+)', page) == ["0.807", "0.607", "0.507"]
    values = re.findall(r'class="heat(?: end)?">([\d.]+)', page)
    assert values == [f"{base + i / 1000:.3f}" for base in (0.8, 0.6, 0.5) for i in range(15)]
    parser.run()
    assert site.read_text() == page


def test_versions_rank_independently(site):
    root = site.parent / "submissions"
    add_model(root, "model", SPLITS[0], 0.6)
    add_model(root, "model", SPLITS[0], 0.8005, version="0.2.0.dev13")
    LeaderboardParser(root, site.parent).run()
    old, new = site.read_text().split("<template")
    assert re.findall(r'class="total">([\d.]+)', old) == ["0.607"]
    assert re.findall(r'class="total">([\d.]+)', new) == ["0.807"]
    assert 'data-task="delta_frame_brightness"' in new
    assert 'data-task="frame_brightness"' not in new and 'data-task="local_flow"' not in new
    assert new.count('class="heat') == 14


@pytest.mark.parametrize("package", [None, "0.1.8", "0.2", "0.2.0.dev5"])
def test_v02_requires_compatible_package(package):
    with pytest.raises(ValueError):
        check_version({"neuroprobe_version": package} if package else {}, Path("v0.2/model"))


@pytest.mark.parametrize("package", [None, "0.1.*", "0.2.0"])
def test_new_v01_requires_exact_package(package):
    with pytest.raises(ValueError):
        check_version({"neuroprobe_version": package}, ROOT / "leaderboard/v0.1/new")


def test_real_submissions_render_and_regenerate_stably(site):
    parser = LeaderboardParser(website_dir=site.parent)
    parser.run()
    page = site.read_text()
    for version, section, tasks in zip(("v0.1", "v0.2"), page.split("<template"), (15, 14)):
        root = ROOT / "leaderboard" / version
        for split in SPLITS:
            rows = section.split(f'aria-label="{split}"')[1].split("</tbody>")[0]
            count = sum(1 for path in root.glob("*") if (path / split).is_dir())
            assert rows.count('class="data"') + rows.count('class="data reference"') == count
            assert rows.count('class="heat') == count * tasks
    parser.run()
    assert site.read_text() == page


@pytest.mark.parametrize("url", ["", None, "javascript:alert(1)", "data:text/plain,example", "https://["])
def test_invalid_or_missing_link_keeps_plain_credit(url):
    meta = {"author": "<author>", "organization": "A & B", "organization_url": url}
    assert author_cell(meta) == '&lt;author&gt; <span class="org">A &amp; B</span>'


def test_rerun_preserves_original_credit():
    meta = {"author": "A", "organization": "Lab", "organization_url": "https://example.org"}
    original = author_cell(meta)
    assert "re-run" not in original
    assert author_cell(dict(meta, neuroprobe_rerun=True)) == original.replace(
        "Lab</a>", 'Lab</a> <span class="rerun">(Neuroprobe re-run)</span>'
    )


def test_reference_is_outside_ranking(tmp_path):
    for name, score in (("reference", .9), ("eligible", .7)):
        add_model(tmp_path, name, "Within-Session", score, version="0.2.0.dev14")
    path = tmp_path / "v0.2/reference/metadata.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), ranked=False,
                                    reference_reason="Possible pretraining overlap")))
    parser = LeaderboardParser(tmp_path)
    rows = "".join(parser.rows(parser.load_all_submissions("v0.2"), "Within-Session", "v0.2"))
    assert rows.index("eligible") < rows.index("Unranked")
    assert rows.count("rank-badge") == 1
    assert 'class="rank">—' in rows and "Possible pretraining overlap" in rows
