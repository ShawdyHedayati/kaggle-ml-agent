#!/usr/bin/env bash
# Creates the shared label set. Usage: ./scripts/create-labels.sh owner/repo
set -euo pipefail
REPO="${1:?usage: $0 owner/repo}"

mk() { gh label create "$1" --repo "$REPO" --color "$2" --description "$3" --force; }

mk "area/llm-supervisors" "7057ff" "Student 1"
mk "area/state-machine"   "0e8a16" "Student 2"
mk "area/ml-tools"        "1d76db" "Student 3"
mk "area/memory"          "fbca04" "Student 4"
mk "area/cli-harness"     "d93f0b" "Student 5"
mk "type/task"            "c5def5" "Planned work"
mk "type/bug"             "b60205" "Something is broken"
mk "type/spike"           "bfd4f2" "Timeboxed experiment"
mk "type/change-request"  "f9d0c4" "Proposal to change scope or approach"
mk "type/adr"             "5319e7" "Architecture decision"
mk "docs-not-needed"      "cccccc" "Skips docs-check. Explain why in the PR."
mk "blocked"              "000000" "Waiting on another PR or sponsor answer"
mk "sponsor-question"     "e99695" "Needs sponsor input"
