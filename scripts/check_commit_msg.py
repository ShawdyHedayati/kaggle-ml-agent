"""Check that a commit message or PR title follows Conventional Commits.

One checker, two callers, so the allowed types can't drift apart:

- the ``commit-msg`` pre-commit hook passes the path of the message file
- the CI ``pr-title`` job passes ``--pr-title "<title>"``

Commit messages that git writes itself (merge commits from ``git merge`` /
``git pull`` / GitHub's "Update branch", and ``fixup!`` / ``squash!`` /
``amend!`` autosquash commits) are allowed in commit-msg mode. They never reach
``main`` because PRs are squash merged, and the PR title becomes the squash
commit. PR titles get no such exemption.

Stdlib only, so it runs anywhere without ``uv sync`` (including Windows).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# Keep in sync with CONTRIBUTING.md section 3.
ALLOWED_TYPES: tuple[str, ...] = (
    "feat",
    "fix",
    "docs",
    "refactor",
    "test",
    "chore",
    "ci",
    "perf",
    "build",
    "spike",
)

CONVENTIONAL_RE = re.compile(
    rf"^(?P<type>{'|'.join(ALLOWED_TYPES)})"
    r"(?:\((?P<scope>[a-z0-9][a-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)

# Subjects git generates for merge commits, e.g.
#   Merge branch 'main' into feat/12-eda-profile
#   Merge branch 'main' of github.com:org/repo into feat/12-eda-profile
#   Merge remote-tracking branch 'origin/main' into feat/12-eda-profile
GIT_MERGE_RE = re.compile(
    r"^Merge (?:branch|branches|remote-tracking branch|tag|commit|pull request) "
)
AUTOSQUASH_RE = re.compile(r"^(?:fixup|squash|amend)! ")

SCISSORS = "# ------------------------ >8 ------------------------"


def subject_line(message: str) -> str:
    """Return the first meaningful line of a commit message.

    Skips blank lines and git's ``#`` comment lines, and ignores everything
    after the scissors line that ``git commit -v`` adds.

    Args:
        message: Raw contents of the commit message file.

    Returns:
        The subject line, stripped, or an empty string if there is none.
    """
    for raw in message.splitlines():
        if raw.startswith(SCISSORS):
            break
        line = raw.strip()
        if line and not line.startswith("#"):
            return line
    return ""


def check(subject: str, *, allow_git_generated: bool) -> str | None:
    """Validate one subject line.

    Args:
        subject: The commit subject or PR title.
        allow_git_generated: Accept merge and autosquash subjects that git writes.

    Returns:
        None if the subject is valid, otherwise a human-readable error.
    """
    if not subject:
        return "message is empty"
    if allow_git_generated and (GIT_MERGE_RE.match(subject) or AUTOSQUASH_RE.match(subject)):
        return None
    if CONVENTIONAL_RE.match(subject):
        return None
    return f"not a Conventional Commit: {subject!r}"


def main(argv: list[str] | None = None) -> int:
    """Run the checker from the command line.

    Args:
        argv: Arguments, defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code, 0 on success and 1 on failure.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("message_file", nargs="?", type=Path, help="commit message file")
    group.add_argument("--pr-title", help="PR title to check (no merge exemption)")
    args = parser.parse_args(argv)

    if args.pr_title is not None:
        subject = args.pr_title.strip()
        allow_git_generated = False
    else:
        text = args.message_file.read_text(encoding="utf-8", errors="replace")
        subject = subject_line(text)
        allow_git_generated = True

    error = check(subject, allow_git_generated=allow_git_generated)
    if error is None:
        return 0

    print(f"[conventional-commit] {error}", file=sys.stderr)
    print("  expected: <type>(<scope>): <summary>  (scope optional, ! = breaking)", file=sys.stderr)
    print(f"  types:    {', '.join(ALLOWED_TYPES)}", file=sys.stderr)
    print("  example:  feat(ml-tools): add cardinality threshold", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
