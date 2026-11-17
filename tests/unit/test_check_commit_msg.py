"""Tests for scripts/check_commit_msg.py (commit-msg hook + CI pr-title)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_commit_msg.py"
_spec = importlib.util.spec_from_file_location("check_commit_msg", SCRIPT)
assert _spec is not None and _spec.loader is not None
ccm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ccm)


@pytest.mark.parametrize(
    "subject",
    [
        "feat(ml-tools): add cardinality threshold to one-hot encoder",
        "fix(memory): prevent duplicate events on replay",
        "docs: fix typo in onboarding",
        "ci(infra): allow merge commits in commit-msg hook",
        "spike(graph): pydantic-graph hello world",
        "refactor(llm)!: rename supervisor outputs",
        "build: bump ruff",
    ],
)
def test_valid_subjects_pass_in_both_modes(subject):
    assert ccm.check(subject, allow_git_generated=True) is None
    assert ccm.check(subject, allow_git_generated=False) is None


@pytest.mark.parametrize(
    "subject",
    [
        "added a thing",
        "feature: add thing",  # unknown type
        "style: reformat",  # not in our list
        "Feat: add thing",  # types are lowercase
        "feat:add thing",  # missing space
        "feat(): add thing",  # empty scope
        "feat(ml tools): add thing",  # space in scope
        "feat: ",  # empty subject
        "",
    ],
)
def test_invalid_subjects_fail(subject):
    assert ccm.check(subject, allow_git_generated=True) is not None


@pytest.mark.parametrize(
    "subject",
    [
        "Merge branch 'main' into feat/12-eda-profile",
        "Merge branch 'main' of github.com:org/kaggle-ml-agent into fix/31-jsonl",
        "Merge remote-tracking branch 'origin/main' into docs/7-adr",
        "Merge pull request #14 from org/docs/1A-spike",
        "fixup! feat(cli): add --state-file",
        "squash! fix(memory): dedupe events",
        "amend! docs: onboarding",
    ],
)
def test_git_generated_allowed_in_commits_not_pr_titles(subject):
    assert ccm.check(subject, allow_git_generated=True) is None
    assert ccm.check(subject, allow_git_generated=False) is not None


def test_subject_line_skips_comments_and_scissors():
    msg = (
        "\n# Please enter the commit message\n"
        "Merge branch 'main' into feat/12-eda\n\n"
        "# Conflicts:\n#\tsrc/x.py\n"
    )
    assert ccm.subject_line(msg) == "Merge branch 'main' into feat/12-eda"
    verbose = "# ------------------------ >8 ------------------------\ndiff --git a b\n"
    assert ccm.subject_line(verbose) == ""


def test_main_reads_message_file(tmp_path):
    msg = tmp_path / "COMMIT_EDITMSG"
    msg.write_text("Merge branch 'main' into spike/9-graph\n", encoding="utf-8")
    assert ccm.main([str(msg)]) == 0
    msg.write_text("wip\n", encoding="utf-8")
    assert ccm.main([str(msg)]) == 1


def test_main_pr_title_mode():
    assert ccm.main(["--pr-title", "spike(graph): retry counter timing"]) == 0
    assert ccm.main(["--pr-title", "Merge branch 'main' into x"]) == 1
