#!/usr/bin/env python3
"""
Script to parse leaderboard results and generate HTML tables for the Neuroprobe website.
This script loads all submission results from the leaderboard folder, calculates overall AUROC
scores, ranks models, and updates the index.html file with the generated tables.
"""

import json
import re
import statistics
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

WEBSITE = Path(__file__).resolve().parent
SPLITS = ("Within-Session", "Cross-Session", "Cross-Subject")
V02_MARKED_MODELS = {
    "Population Transformer (global z-scoring)",
    "PopulationTransformer (off-the-shelf; per-window STFT z-scoring)",
    "BrainBERT (frozen; off-the-shelf; per-window STFT z-scoring)",
}

# Each column is (submission key, full label, line-broken heading, compact heading).
COMMON_GROUPS = (
    (
        ("onset", "Sentence Onset", "Sentence<br>onset", "Sent.<br>onset"),
        ("speech", "Speech", "Speech", ""),
        ("word_index", "Word Position", "Word<br>position", ""),
        ("word_gap", "Inter-word Gap", "Inter-word<br>gap", "Word<br>gap"),
        ("gpt2_surprisal", "GPT-2 Surprisal", "GPT-2<br>surprisal", ""),
        ("word_head_pos", "Head Word Position", "Head<br>position", ""),
        ("word_part_speech", "Part of Speech", "Part of<br>speech", ""),
        ("word_length", "Word Length", "Word<br>length", ""),
    ),
    (
        ("volume", "Volume", "Volume", ""),
        ("delta_volume", "Delta Volume", "Delta<br>volume", ""),
        ("pitch", "Voice Pitch", "Voice<br>pitch", ""),
    ),
)
FLOW = ("global_flow", "Global Optical Flow", "Global<br>flow", "")
FACES = ("face_num", "Number of Faces", "Face<br>count", "")
VISION = {
    "v0.1": (
        FLOW,
        ("local_flow", "Local Optical Flow", "Local<br>flow", ""),
        ("frame_brightness", "Frame Brightness", "Frame<br>brightness", "Frame<br>bright."),
        FACES,
    ),
    "v0.2": (
        FLOW,
        ("delta_frame_brightness", "Delta Frame Brightness", "Delta<br>brightness", "Delta<br>bright."),
        FACES,
    ),
}


def find_submissions(root, version):
    return sorted(d for d in (root / version).glob("*") if d.is_dir())


def check_version(metadata, directory):
    version = directory.parent.name
    if version == "v0.2-multiclass":
        if metadata.get("binary_tasks") is not False or metadata.get("metric") != "macro_ovr_auroc":
            raise ValueError(f"{directory}: expected multiclass labels and macro one-vs-rest AUROC")
        version = "v0.2"
    elif metadata.get("binary_tasks") is False:
        raise ValueError(f"{directory}: multiclass results belong in v0.2-multiclass")
    package = metadata.get("neuroprobe_version")
    if version == "v0.1" and package == "0.1.*":
        # Only entries published before package tracking can have an unknown patch.
        history = directory.parent / "historical.txt"
        if history.is_file() and directory.name in history.read_text(encoding="utf-8").splitlines():
            return
    patterns = {
        "v0.1": r"0\.1\.(?:0|[1-9]\d*)",
        # Earlier dev builds had different tasks, splits or electrodes.
        "v0.2": r"0\.2\.(?:0\.dev1[1-4]|0|[1-9]\d*)",
    }
    if not isinstance(package, str) or not re.fullmatch(patterns[version], package):
        raise ValueError(f"{directory}: expected an exact {version} neuroprobe_version, got {package!r}")


def task_columns(version):
    groups = (*COMMON_GROUPS, VISION[version])
    for group in groups:
        for task in group:
            end = task == group[-1] and group != groups[-1]
            yield (*task, " end" if end else "")


def task_headers(version):
    for key, title, label, compact, boundary in task_columns(version):
        if compact:
            label = (
                f'<span class="full-label">{label}</span>'
                f'<span class="short-label">{compact}</span>'
            )
        yield f'<th class="task{boundary}" scope="col" data-task="{key}" title="{title}">{label}</th>'


def submission_link(url):
    """Allow web links and the bare domains used by some older submissions."""
    url = (url or "").strip()
    if not url or any(c.isspace() for c in url):
        return None
    if "://" not in url:
        url = "https://" + url
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or "." not in (parts.hostname or ""):
            return None
        if parts.username is not None or parts.password is not None:
            return None
    except ValueError:
        return None
    return parts


def author_cell(metadata):
    author = escape(metadata["author"])
    org = escape(metadata["organization"])
    link = submission_link(metadata.get("organization_url"))
    if link:
        path = link.path.strip("/")
        profile = link.hostname == "github.com" and path and "/" not in path
        name = author if profile else org
        anchor = f'<a href="{escape(link.geturl())}" target="_blank" rel="noopener">{name}</a>'
        if profile:
            author = anchor
        else:
            org = anchor
    if metadata.get("neuroprobe_rerun") is True:
        org += ' <span class="rerun">(Neuroprobe re-run)</span>'
    return f'{author} <span class="org">{org}</span>'


class LeaderboardParser:
    def __init__(self, leaderboard_dir=WEBSITE.parent / "leaderboard", website_dir=WEBSITE):
        self.leaderboard_dir = Path(leaderboard_dir)
        self.website_dir = Path(website_dir)
        
    def load_submission(self, submission_dir: Path) -> Optional[Dict[str, Any]]:
        """Load a single submission's metadata and results."""
        
        # Load metadata
        metadata_file = submission_dir / "metadata.json"
        if not metadata_file.exists():
            print(f"Warning: No metadata.json found in {submission_dir}")
            return None
            
        with open(metadata_file, encoding="utf-8") as f:
            metadata = json.load(f)
            
        # Load results for each split type
        submission_data = {
            'metadata': metadata,
            'submission_dir': submission_dir.name,
            'results': {}
        }
        
        # Check for each split type
        for split_type in SPLITS:
            split_dir = submission_dir / split_type
            if split_dir.exists():
                submission_data['results'][split_type] = self.load_split_results(split_dir)
                
        return submission_data
    
    def load_split_results(self, split_dir: Path) -> Dict[str, Any]:
        """Load results for a specific split (Cross-Session, Cross-Subject, etc.)."""
        
        results = {}
        
        # Load all population_*.json files
        for task_file in split_dir.glob("population_*.json"):
            task_name = task_file.stem.replace("population_", "")
            
            with open(task_file, 'r') as f:
                task_data = json.load(f)
                
            # Calculate average AUROC across all sessions for this task
            auroc_scores = []
            
            for session_name, session_data in task_data.get('evaluation_results', {}).items():
                population_data = session_data.get('population', {})
                for time_bin_name, time_bin_data in population_data.items():
                    if time_bin_name != 'one_second_after_onset': continue
                    folds = time_bin_data.get('folds', [])
                    for fold in folds:
                        test_roc_auc = fold.get('test_roc_auc')
                        if test_roc_auc is not None:
                            auroc_scores.append(test_roc_auc)
            
            if auroc_scores:
                results[task_name] = {
                    'mean_auroc': statistics.mean(auroc_scores),
                    'all_auroc_scores': auroc_scores,
                    'num_evaluations': len(auroc_scores)
                }
                
        return results
    
    def calculate_overall_auroc(self, split_results: Dict[str, Any]) -> float:
        """Calculate overall AUROC by averaging across all tasks."""
        
        if not split_results:
            return 0.0
            
        task_aurocs = []
        for task_name, task_data in split_results.items():
            if 'mean_auroc' in task_data:
                task_aurocs.append(task_data['mean_auroc'])
                
        return statistics.mean(task_aurocs) if task_aurocs else 0.0
    
    def load_all_submissions(self, version="v0.1") -> List[Dict[str, Any]]:
        """Load all submissions from the leaderboard directory."""
        
        submissions = []
        
        for directory in find_submissions(self.leaderboard_dir, version):
            submission = self.load_submission(directory)
            if submission:
                check_version(submission["metadata"], directory)
                submissions.append(submission)

        return submissions
    
    def rank_submissions(self, submissions: List[Dict[str, Any]], split_type: str) -> List[Dict[str, Any]]:
        """Rank submissions by overall AUROC for a specific split type."""
        
        # Filter submissions that have results for this split type
        valid_submissions = []
        for submission in submissions:
            if submission['results'].get(split_type):
                overall_auroc = self.calculate_overall_auroc(submission['results'][split_type])
                submission_copy = submission.copy()
                submission_copy['overall_auroc'] = overall_auroc
                valid_submissions.append(submission_copy)
        
        # Sort by overall AUROC (descending)
        valid_submissions.sort(key=lambda x: x['overall_auroc'], reverse=True)
        
        return valid_submissions

    def rows(self, submissions, split, version):
        for rank, submission in enumerate(self.rank_submissions(submissions, split), 1):
            meta = submission["metadata"]
            scores = submission["results"][split]
            try:
                date = datetime.fromtimestamp(meta["timestamp"], timezone.utc).date().isoformat()
            except (OSError, OverflowError, ValueError):
                date = "Unknown"
            badge = str(rank)
            if rank <= 3:
                medal = ("gold", "silver", "bronze")[rank - 1]
                badge = f'<span class="rank-badge {medal}">{rank}</span>'
            model = escape(meta["model_name"]).replace("_", "_<wbr>")
            if version == "v0.2" and meta["model_name"] in V02_MARKED_MODELS:
                model += "<sup>*</sup>"
            package = meta.get("neuroprobe_version")
            tooltip = f' title="Neuroprobe {escape(package)}"' if package != "0.1.*" else ""
            yield '<tr class="data">'
            yield f'    <td class="rank">{badge}</td>'
            yield f'    <td class="model"{tooltip}>{model}</td>'
            yield f'    <td class="author">{author_cell(meta)}</td>'
            yield f'    <td class="date"><time datetime="{date}">{date}</time></td>'
            yield f'    <td class="total">{submission["overall_auroc"]:.3f}</td>'
            for key, _, _, _, boundary in task_columns(version):
                value = f'{scores[key]["mean_auroc"]:.3f}' if key in scores else "—"
                yield f'    <td class="heat{boundary}">{value}</td>'
            yield '</tr>'

    def run(self):
        """Replace only generated regions. Keep the static site runnable from disk."""
        index = self.website_dir / "index.html"
        page = index.read_text(encoding="utf-8")
        regions = {}
        for version, prefix in (("v0.1", ""), ("v0.2", "v02_")):
            submissions = self.load_all_submissions(version)
            regions[prefix + "tasks"] = task_headers(version)
            for split in SPLITS:
                marker = prefix + "population_" + split.lower().replace("-", "_")
                regions[marker] = self.rows(submissions, split, version)

        for name, lines in regions.items():
            start = f"<!-- BEGIN {name} -->"
            end = f"<!-- END {name} -->"
            if page.count(start) != 1 or page.count(end) != 1:
                raise ValueError(f"Expected one pair of markers for {name}")
            before, after = page.split(start)
            if end not in after:
                raise ValueError(f"Out-of-order markers for {name}")
            indent = before.rsplit("\n", 1)[-1]
            content = "".join(indent + line + "\n" for line in lines)
            page = before + start + "\n" + content + indent + end + after.split(end)[1]

        index.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    LeaderboardParser().run()
