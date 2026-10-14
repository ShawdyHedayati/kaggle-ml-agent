# Kaggle Agentic ML Capstone Requirements

## Purpose

This document defines the proposed capstone for an agentic workflow that takes a
Kaggle tabular dataset through an explainable, reproducible scikit-learn machine
learning workflow. The system is intended to feel like a small member of this
workspace: typed state, explicit stages, deterministic gates, bounded model
authority, resumable evidence, and tests that prove behavior.

The project is not an autonomous data scientist that silently writes and runs
arbitrary code. It is a supervised workflow that uses an LLM for planning,
explanation, and critique while deterministic Python code owns data inspection,
preprocessing, training, cross-validation, metrics, and artifact production.

## Repository Grounding

The design is based on these active workspace patterns:

- [Agentic harness](./agentic-harness.md) separates deterministic gates and
  validation from model synthesis, and uses Pydantic models at boundaries.
- The workspace's [Python environment policy](../development/python-environment-policy.md)
  and [mise configuration](../../mise.toml) establish the toolchain direction:
  `mise` manages tools and `uv` manages Python environments and dependencies.

## Scope and Assumptions

### MVP scope

- One tabular dataset per run, supplied by a Kaggle URL, Kaggle download, or
  local file selected by the user.
- Supervised regression and binary or multiclass classification.
- Pandas or Polars for tabular inspection and scikit-learn for modeling.
- A CLI and a machine-readable artifact directory. A web UI is optional.
- A configured LLM provider is optional for deterministic tests, but the workflow
  must still run in a non-LLM demonstration mode with a fixed planning policy.

### Explicit exclusions from MVP

- Image, audio, text, geospatial, time-series forecasting, and reinforcement
  learning workflows.
- Unrestricted generated Python, shell commands, network access, or package
  installation during a run.
- Claims that a model is causal, production-ready, or generally valid outside
  the held-out evaluation data.

### Recommended stretch scope

- Time-aware and group-aware validation selected from dataset evidence.
- Human approval checkpoints exposed through a web UI.
- Additional Kaggle file formats and larger-than-memory datasets.
- Experiment comparison across multiple runs.
- A sandboxed code-generation lane, admitted only after the constrained MVP is
  working and security-tested.

## Actors and Run Contract

| Actor | Responsibility |
| -- | -- |
| User | Supplies the dataset, target, task constraints, and approval decisions. |
| Workflow | Executes typed stages, records state, and produces artifacts. |
| Planner | Proposes the task framing, candidate models, preprocessing, and CV plan. |
| Critiquer | Reviews a typed plan or result against evidence and returns accept, revise, or reject. |
| Deterministic executor | Performs data inspection, transformations, fitting, prediction, scoring, and checks. |

Every run shall have a stable `run_id`, an immutable input manifest, a state
schema version, a random seed, and a terminal outcome of `completed`, `rejected`,
`failed`, or `cancelled`.

## Functional Requirements

### Ingestion and data understanding

**FR-001 Dataset intake.** The system shall accept a Kaggle dataset reference or
local tabular file and identify all candidate data files before modeling.

**FR-002 Input manifest.** The system shall record the source reference, local
file names, file sizes, SHA-256 content digests, retrieval time when applicable,
dataset license or attribution metadata when available, and the selected target
column. A run shall not depend on a mutable "latest" download without recording
the resolved input identity.

**FR-003 Schema validation.** The system shall report row count, column count,
column names, inferred data types, duplicate column names, constant columns,
missingness, and parse failures. Invalid or ambiguous target selection shall
stop the workflow with an actionable user message.

**FR-004 Exploratory data analysis.** The system shall produce a deterministic EDA
artifact covering distributions, cardinality, missing values, duplicate rows,
outlier indicators, target distribution, and class balance where applicable.
EDA shall distinguish observations from recommendations.

**FR-005 Task framing.** The system shall classify the requested task as regression
or classification using deterministic evidence plus user confirmation. It shall
record the target type, feature roles, excluded columns, and the reason for the
final framing. Unsupported task types shall be refused rather than guessed.

### Planning and model choice

**FR-006 Candidate model plan.** The system shall propose at least one baseline
and a bounded candidate set appropriate to the task. The plan shall document the
choice and trade-offs for each candidate, including interpretability, expected
training cost, assumptions, and sensitivity to scaling or outliers.

**FR-007 Baselines.** Regression runs shall include a naive baseline such as
`DummyRegressor`; classification runs shall include a naive baseline such as
`DummyClassifier`. The final report shall compare every selected model with its
baseline.

**FR-008 Plan review gate.** Before fitting a non-baseline model, the workflow shall
pass the plan through a review gate. The gate shall return a typed decision:
`accept`, `revise`, or `reject`, with evidence and recommendations. Revision
attempts shall be bounded and exhausted plans shall become an explicit terminal
outcome.

### Preparation and modeling

**FR-009 Leakage-safe preprocessing.** The system shall build preprocessing with
scikit-learn `Pipeline` and `ColumnTransformer` objects so imputation, encoding,
feature selection, and scaling are fitted only on training folds. No preprocessing
statistics may be learned from the test set.

**FR-010 Appropriate transformations.** The workflow shall select and document
numeric and categorical handling, missing-value strategy, unknown-category
handling, and scaling behavior. Scaling shall be applied when required by the
algorithm and omitted when it adds no value, with the reason recorded.

**FR-011 Data split.** The workflow shall produce `X_train`, `y_train`, `X_test`,
and `y_test` using a recorded split policy and seed. Classification shall use
stratification when valid. Group-aware or time-aware splits shall be selected or
requested when EDA indicates that random row splitting would leak information.

**FR-012 Cross-validation plan.** The workflow shall select and document an
appropriate CV strategy, number of folds, scoring metrics, and search method.
`GridSearchCV`, `RandomizedSearchCV`, or an equally explicit bounded strategy is
acceptable. Search shall operate on the complete preprocessing-plus-estimator
pipeline, not on preprocessed full data.

**FR-013 Fit and predict.** The deterministic executor shall fit the selected
pipeline on training data, generate test predictions, and persist the fitted
model or a reproducible serialization when the selected estimator supports it.

**FR-014 Evaluation.** Regression runs shall report MAE, RMSE, and $R^2$ for the
test set and cross-validation summary. Classification runs shall report metrics
appropriate to class balance and user intent, including accuracy or balanced
accuracy, precision, recall, F1, and ROC-AUC when defined. Undefined metrics shall
be reported as unavailable with a reason, never silently converted to zero.

**FR-015 Model diagnostics.** The report shall compare candidates and baseline,
show fold variation, identify overfitting or underfitting indicators, and state
whether the result is trustworthy for the stated evaluation design. It shall not
rank a model on one metric without showing the relevant trade-offs.

**FR-016 Result review gate.** Before completion, a reviewer shall inspect the
structured plan, preprocessing summary, CV results, metrics, warnings, and data
quality findings. Rejection shall return actionable revision feedback and shall
not publish a misleading final report.

### Workflow state, memory, and evidence

**FR-017 Explicit state graph.** The workflow shall implement typed graph nodes or
an equivalent explicit state machine for at least:

1. `ingest`
2. `profile`
3. `frame_task`
4. `plan`
5. `review_plan`
6. `prepare_and_search`
7. `evaluate`
8. `review_result`
9. `persist`

Each node shall have declared inputs, outputs, failure behavior, and legal next
states. Deterministic computations shall remain callable independently of the
graph for testing.

**FR-018 Stateful memory.** The workflow shall append typed JSONL events for state
transitions, decisions, warnings, retries, and artifact creation. It shall also
write a materialized state snapshot that can be reloaded without replaying the
entire run. JSONL records shall include a schema version and run identity.

**FR-019 Resume and idempotency.** A run interrupted after a completed stage shall
resume from the last valid checkpoint without repeating expensive search unless
the input digest, code version, dependency lock, or relevant plan changed. A
replayed event shall not duplicate artifacts or final results.

**FR-020 Compaction.** If memory compaction is implemented, it shall preserve the
run manifest, state transitions, review decisions, artifact digests, warnings,
and unresolved questions. Compaction shall produce a new typed summary linked to
the records it replaces; it shall not erase audit evidence.

**FR-021 Artifact bundle.** A completed or rejected run shall produce a manifest,
EDA report, plan and review decisions, preprocessing/model configuration, CV
results, metrics, predictions where permitted, warnings, and a final user-facing
summary. Every artifact shall be content-addressed or digest-bound in the
manifest.

**FR-022 User control.** The user shall be able to provide or override the target,
task type, excluded columns, split strategy, metric priorities, search budget,
random seed, and whether to continue after a review recommendation. Overrides
shall be recorded as user decisions, not hidden prompt context.

**FR-023 Failure handling.** The workflow shall classify failures as invalid input,
unsupported task, transient provider failure, deterministic execution failure,
review rejection, or resource budget exhaustion. Each terminal failure shall
include a remediation message and preserve the evidence collected before failure.

**FR-024 Reproducible report.** The user shall be able to inspect why the workflow
selected the task framing, preprocessing, estimator, hyperparameter search, CV
strategy, and final model, with links from each claim to an artifact or metric.

## Non-Functional Requirements

**NFR-001 Reproducibility.** Identical input digest, code revision, lockfile,
configuration, seed, and model-provider settings shall produce equivalent
structured results within documented numerical tolerance.

**NFR-002 Correctness and leakage prevention.** The implementation shall make it
structurally difficult to fit preprocessing, feature selection, or tuning on test
data. Tests shall include a deliberately leaky implementation and prove the
workflow rejects or avoids it.

**NFR-003 Bounded autonomy.** LLM output shall never directly decide a metric,
mutate the dataset, fit a model, or publish an artifact. It shall propose typed
values that deterministic validators and user gates can accept or reject.

**NFR-004 Execution isolation.** The MVP shall not execute arbitrary generated
code. Any future code-generation lane shall use an isolated process or sandbox,
resource limits, an explicit network policy, and an allowlisted dependency
surface before it is enabled.

**NFR-005 Auditability.** A reviewer shall be able to reconstruct the run from
the manifest, JSONL event stream, state snapshot, artifacts, configuration, and
version information without reading model-provider transcripts.

**NFR-006 Data protection.** Logs and artifacts shall not expose API keys,
credentials, access tokens, or private dataset content beyond the configured
retention policy. Secrets shall be supplied through local configuration or an
approved secret store, never committed to source or embedded in prompts.

**NFR-007 Resilience.** Provider timeouts, malformed structured output, transient
errors, and exhausted search budgets shall have bounded retries and explicit
degraded or terminal outcomes. The workflow shall not loop indefinitely.

**NFR-008 Availability of deterministic mode.** Unit tests and a classroom demo
shall run without network access or an LLM by using a fixed planner and local
fixtures. The core ML workflow shall remain useful in that mode.

**NFR-009 Performance bounds.** The project shall define configurable row, column,
memory, wall-clock, model-count, fold-count, and hyperparameter-evaluation
budgets. The run report shall state when a budget affects the result.

**NFR-010 Portability.** Development shall use the repository toolchain pattern:
`mise` for pinned tools and task entry points, `uv` for Python environments,
dependencies, and execution, and a supported Python version documented in the
project. The project shall run on Windows and at least one Unix-like platform.

**NFR-011 Maintainability.** Python modules shall use type annotations, Pydantic
models for external and workflow contracts, small deterministic functions, and a
deliberate public API. LLM-provider code, graph orchestration, and ML execution
shall be separable for testing.

**NFR-012 Testability.** The test suite shall include focused unit tests for data
validation, split selection, leakage prevention, metric calculation, review
decisions, state transitions, retry bounds, JSONL replay, and artifact manifests;
integration tests shall exercise at least one complete local fixture run.

**NFR-013 Observability.** Logs shall be structured and correlated by `run_id` and
stage. They shall record timing, attempt number, selected strategy, and outcome
without logging secrets or unrestricted prompts by default.

**NFR-014 Usability.** A new user shall be able to install the project, run a
documented local example, locate the final report, and understand warnings and
limitations without inspecting source code. CLI errors shall identify the failed
stage and the next action.

**NFR-015 Dependency discipline.** Direct dependencies shall be declared in
`pyproject.toml`, resolved in `uv.lock`, and selected for compatible wheels on
the supported platforms. The project shall not install packages dynamically
during a workflow run.

**NFR-016 Documentation.** The repository shall document setup, CLI commands,
workflow states, artifact schemas, model-selection policy, review policy,
security boundaries, limitations, and a worked example. Documentation shall
describe observed behavior rather than aspirational features.

## Verification and Acceptance Matrix

| Requirement family | Minimum evidence |
| -- | -- |
| FR-001 to FR-005 | Fixture-based ingestion and EDA tests plus a checked-in sample report. |
| FR-006 to FR-008 | Golden plan fixture showing baseline, rationale, typed review decision, revision, and rejection paths. |
| FR-009 to FR-016 | Regression and classification fixtures asserting pipeline composition, split integrity, CV behavior, metrics, and diagnostic warnings. |
| FR-017 to FR-020 | Graph-routing tests, JSONL replay test, interruption/resume test, and bounded retry test. |
| FR-021 to FR-024 | Manifest schema test, artifact digest test, user override test, and failure-report test. |
| NFR-001 to NFR-003 | Two identical local runs with equivalent manifests and a test proving model text cannot bypass deterministic gates. |
| NFR-004 to NFR-007 | Isolation or non-execution test, timeout/retry tests, and no-secret log assertions. |
| NFR-008 to NFR-012 | Offline end-to-end fixture run, focused unit suite, type/lint checks, and coverage of critical branches. |
| NFR-013 to NFR-016 | Structured log inspection, Windows and Unix setup evidence, documentation walkthrough, and frozen dependency check. |

The capstone acceptance run should be explicit and reproducible. At minimum, the
team should provide equivalent project-owned commands for:

```text
mise run setup
mise run test
mise run lint
mise run demo
```

Each task should delegate Python execution to `uv`; the exact task names may vary
if the README documents the replacement commands.

## Recommended Delivery Sequence

1. Build deterministic ingestion, EDA, split, preprocessing, baseline, model,
   CV, metrics, and artifact code with fixture tests.
2. Add typed Pydantic contracts and the explicit graph around those operations.
3. Add JSONL events, snapshots, replay, and idempotent artifact persistence.
4. Add planner and reviewer agents with bounded revision gates, while preserving
   deterministic mode.
5. Add resume/failure demonstrations, security checks, documentation, and the
   final end-to-end acceptance run.

The team should treat the ML executor as the product and the LLM as a bounded
co-pilot. That ordering keeps the capstone useful, testable, and aligned with the
workspace's agentic engineering practice.
