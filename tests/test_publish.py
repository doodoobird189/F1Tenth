"""Tests for publishing results into the README."""

from __future__ import annotations

from pathlib import Path

import pytest

from f1tenth_rl.publish import END, START, publish, splice_results

README = f"# Title\n\n## Results\n\n{START}\nold table\n{END}\n\n## Method\ntext\n"


def test_splice_replaces_only_the_marked_section() -> None:
    out = splice_results(README, "| new | table |", "from report.md")

    assert "old table" not in out
    assert "| new | table |" in out and "_from report.md_" in out
    assert out.startswith("# Title\n\n## Results\n\n")
    assert out.endswith(f"{END}\n\n## Method\ntext\n")


def test_splice_is_idempotent() -> None:
    once = splice_results(README, "report", "note")
    assert splice_results(once, "report", "note") == once


@pytest.mark.parametrize(
    "bad",
    [
        "# no markers",
        f"{START}\n{START}\n{END}",
        f"{END}\nx\n{START}",
    ],
)
def test_splice_rejects_malformed_markers(bad: str) -> None:
    with pytest.raises(ValueError, match="marker"):
        splice_results(bad, "report", "note")


def test_publish_copies_report_and_updates_readme(tmp_path: Path) -> None:
    final = tmp_path / "results" / "final" / "main"
    final.mkdir(parents=True)
    (final / "report.md").write_text("## Final\n| a | b |\n")
    (final / "meta.yaml").write_text("git_revision: abc1234\n")
    (tmp_path / "README.md").write_text(README)

    dest = publish("main", tmp_path)

    assert (dest / "report.md").read_text() == "## Final\n| a | b |\n"
    assert (dest / "meta.yaml").is_file()
    readme = (tmp_path / "README.md").read_text()
    assert "| a | b |" in readme and "docs/results/main/report.md" in readme


def test_publish_without_final_report_explains_what_to_run(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="f1tenth-rl evaluate"):
        publish("main", tmp_path)
