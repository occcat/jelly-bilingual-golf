# AGENTS.md

Operational rules for contributors and coding agents working on `jelly-bilingual-golf`.

This file is intentionally concise and follows **progressive disclosure**: read the short rules below first, then open the linked normative specifications under `./docs/` before executing workflows, running expensive tests, or modifying system architecture.

> **Governance Lock:** Do not edit `AGENTS.md` without explicit user permission.

## Progressive Disclosure Map

- **Git, `.worktree`, Branch, and PR/MR Workflow:** [docs/git-workflow.md](docs/git-workflow.md)
- **Cost-Aware Tiered Testing Strategy:** [docs/testing-strategy.md](docs/testing-strategy.md)
- **System & Jelly Classifier Architecture:** [docs/architecture.md](docs/architecture.md)
- **Colab 2-Slot GPU Orchestration Protocol:** `docs/colab_protocol.md` *(maintained by the Colab trainer workstream)*

## Repository Boundaries

- The default branch is `main`. Keep the root repository working tree checked out cleanly on the latest `origin/main` at all times.
- Perform all development inside an isolated worktree under `.worktree/<capability-slug>` on a unique English branch named `$USER/<capability-slug>`.
- Keep directory ownership clean across modules:
  - `jelly_engine/` — Jelly SBCS codepage encoding, feature extractors, chaotic weight dictionaries, and compiler.
  - `datasets/` — Bilingual Chinese + English handwritten benchmark builders, manifests, and Colab loaders.
  - `trainers/` — PyTorch GPU discrete dictionary optimizers and concurrency-limited Colab job runners.
  - `models/` — Compiled `.jelly` SBCS programs and compact JSON evaluation metadata.
  - `web_demo/` — Interactive browser inference showcase.
  - `tests/` — Tiered pytest suites (`test_*`).
  - `docs/` — Normative workflow specs, testing runbooks, and architecture documentation.
- Never commit raw datasets, `.npz` bundles, `.pth`/`.pt` checkpoints, `.colab_locks/`, virtual environments, or `.worktree/` directories. Verify `.gitignore` covers new build or cache paths before staging.

## Commits

- Follow the **Conventional Commits** specification in English: `type(scope): concise subject`.
  - Standard types: `feat`, `fix`, `docs`, `chore`, `refactor`, `test`, `perf`, `ci`, `build`.
  - Scopes are concise lowercase module identifiers (e.g., `repo`, `agents`, `jelly`, `data`, `train`, `colab`, `workflow`, `readme`).
- **Strictly multi-line and detailed:** every commit message MUST consist of a subject line, a blank line, and a detailed body (paragraphs and/or bullet points). Single-line commits are prohibited.
- **Content scope:** the commit message MUST contain **only** a clear description of what changed and why (the rationale). Do not include unrelated commentary, greetings, or raw terminal dumps.
- **Per-milestone commits:** commit every small, self-contained milestone individually on the working branch rather than squashing an entire feature into one commit.

```text
# Good
feat(jelly): add multi-class chaotic sine dictionary compiler

Implement `get_dictionary` and `compile_jelly` supporting arbitrary
feature dimensions and class counts (C=10, 25, 52) over Jelly's 250
non-delimiter SBCS string-literal bytes.

Rationale:
- Generalizing beyond the 96-byte 10-class MNIST baseline enables
  unified compilation for Bilingual-Digits-25 and Bilingual-Chars-52.
- Restricting weight bytes to indices 0..249 avoids delimiter collisions
  with Jelly string tokens (indices 250..255).

# Bad
feat: update jelly stuff
```

## Branch, `.worktree`, and PR/MR Workflow

Full normative runbook: [docs/git-workflow.md](docs/git-workflow.md).

1. Sync local `main` to the latest `origin/main` in the root repository directory without creating feature edits there.
2. Check both local (`git branch -a`) and remote (`git ls-remote --heads origin`) branches to guarantee the English branch name `$USER/<capability-slug>` does not already exist.
3. Create an isolated worktree under `.worktree/<capability-slug>` branched from `main` (verify `.worktree` is ignored in `.gitignore`).
4. Commit each small milestone separately using detailed, strictly multi-line English Conventional Commits.
5. Run the appropriate test tier(s) for the change, confirm `git status` has zero unintended files, and push `$USER/<capability-slug>` to `origin`.
6. Open a GitHub PR / GitLab MR into `main` written in English containing five required sections: **Implementation Plan & Design**, **Test Plan**, **Test Execution Process**, **Test Results**, and **Test Conclusion**, then merge it directly once verified.
7. After merging, verify the commits are present on `main`, delete and prune all merged local and remote branches, remove the `.worktree/<capability-slug>` checkout cleanly leaving zero residue, and fast-forward local `main` to `origin/main`.
8. When a task spans multiple repositories, apply steps 1–7 independently to every affected repository.

## Testing & Compute Cost Discipline

Full tiered matrix and commands: [docs/testing-strategy.md](docs/testing-strategy.md).

- Account for wall-clock latency and compute cost before running tests. Always run the cheapest tier that validates your change first.
  - **Tier 1 (`tier1-fast`, < 5s, CPU-only):** Unit tests, schema/manifest validation, YAML/hygiene checks, and synthetic tensor tests. Run on every milestone commit.
  - **Tier 2 (`tier2-jelly-equivalence`, ~5–30s, CPU-only):** Bit-exact Python simulator vs. official `jelly` CLI execution on sampled $28 \times 28$ images and exact raw SBCS byte-count checks (`C=10`, `C=25`, `C=52`). Run before opening PRs touching `jelly_engine/` or `models/`.
  - **Tier 3 (`tier3-full`, minutes, dataset + optional Colab GPU):** Full-split accuracy verification (`MNIST` 10k, `Bilingual-Digits-25`, `Bilingual-Chars-52`) and Colab GPU discrete optimization benchmarks. Run explicitly on demand only.
- Never exceed **2 concurrent Colab GPU sessions**; always acquire `.colab_locks/slot_{1|2}.lock` and disconnect/delete the runtime immediately after execution.

## CI Policy

- GitHub Actions workflows (`.github/workflows/ci.yml`) MUST be **manual-only** (`on: workflow_dispatch`).
- Never add automatic `push` or `pull_request` triggers to CI workflows unless explicitly authorized by the user.

## Maintainer Checklist Before Handoff

- `git status --porcelain` is empty in both the worktree and the root `main` checkout.
- Every commit in `git log main..HEAD` is a detailed, multi-line English Conventional Commit covering a single milestone.
- Only owned files for the task appear in `git diff --name-only main...HEAD`.
- All required test tiers for the changed modules passed and are documented in the PR description.
