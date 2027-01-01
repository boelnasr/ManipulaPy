"""Static checks on ``draft-pdf.yml``: attach the PDF, never touch the note.

``softprops/action-gh-release`` replaces the release body when
``generate_release_notes`` is set, and creates a release when none exists. The
workflow therefore runs once a release is published, and only uploads a file.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _workflow() -> dict:
    return yaml.safe_load(
        (ROOT / ".github" / "workflows" / "draft-pdf.yml").read_text(encoding="utf-8")
    )


def test_runs_only_after_a_release_exists() -> None:
    # PyYAML reads the bare ``on:`` key as the boolean True.
    assert _workflow()[True] == {"release": {"types": ["published"]}}


def test_release_step_only_attaches_the_pdf() -> None:
    steps = _workflow()["jobs"]["paper-draft"]["steps"]
    release_steps = [s for s in steps if "action-gh-release" in s.get("uses", "")]
    assert [s["with"] for s in release_steps] == [{"files": "paper/paper.pdf"}]
    assert not any("gh release" in s.get("run", "") for s in steps)
