# Git, `.worktree`, Branch, and PR/MR Workflow

This document is the normative step-by-step specification referenced by [AGENTS.md](../AGENTS.md). Every contributor and agent working on `jelly-bilingual-golf` must follow this lifecycle strictly.

## 1. Core Invariants

- **Root directory stays cleanly on `main`:** Never edit feature files or switch branches inside the root repository checkout. Keeping the root cleanly on `main` allows multiple parallel workstreams to run safely without index or working-tree interference.
- **Work inside `.worktree/`:** All active development happens inside `.worktree/<capability-slug>` created via `git worktree add`. `.worktree`, `.worktree/`, and `.worktrees/` must remain listed in `.gitignore`.
- **Unique English branch naming:** Every working branch must follow `$USER/<capability-slug>` using lowercase English ASCII letters, digits, and hyphens (for example, `huiliu/oss-governance-and-docs`, `huiliu/jelly-engine-baseline`, `huiliu/bilingual-datasets`).
- **Multi-repository independence:** When a task spans more than one repository or project, execute this entire workflow (sync, unique branch check, `.worktree`, per-milestone commits, PR/MR, merge, and full cleanup) independently in each repository.

## 2. Pre-Flight & Worktree Creation

Before starting work on any capability:

1. **Sync `main` in the root repository:**

   ```bash
   git fetch origin --prune
   git checkout main
   git pull --ff-only origin main
   git status --short
   ```

   Confirm the working tree is clean.

2. **Verify `.worktree` is ignored by Git:**

   ```bash
   git check-ignore -v .worktree .worktree/probe
   ```

3. **Verify branch uniqueness locally and remotely:**

   ```bash
   BRANCH="$USER/<capability-slug>"
   git branch -a
   git ls-remote --heads origin "$BRANCH"
   ```

   If the branch already exists locally or on `origin`, pick a distinct English `<capability-slug>` before proceeding. Never overwrite or collide with an active branch.

4. **Create the isolated worktree from `main`:**

   ```bash
   git worktree add ".worktree/<capability-slug>" -b "$BRANCH" main
   cd ".worktree/<capability-slug>"
   ```

## 3. Atomic Per-Milestone Commits

Commit every small, logical milestone separately on `$USER/<capability-slug>` as soon as that milestone is self-contained and verified. Do not accumulate unrelated changes into a single commit.

### Mandatory Commit Message Format

Every commit must satisfy all four rules:

1. **Conventional Commits syntax in English:**
   `<type>(<scope>): <imperative lowercase summary>`
2. **Strictly multi-line and detailed:**
   Subject line (<= 72 chars recommended), followed by one blank line, followed by detailed body paragraphs and/or bullet points.
3. **What and why only:**
   State **only** what changed and the rationale (why the change was made). Exclude greetings, filler, or raw log dumps.
4. **Zero unintended files:**
   Inspect `git status --short` and `git diff --cached --stat` before every commit to confirm no caches, datasets, `.npz` bundles, checkpoints, or temporary files are staged.

Example:

```bash
git commit -m "$(cat <<'EOF'
docs(workflow): document worktree isolation and post-merge pruning

Add a normative branch, worktree, and PR/MR lifecycle specification in
`docs/git-workflow.md` covering pre-flight duplicate checks, milestone
commits, required PR sections, and post-merge cleanup.

Rationale:
- Isolating every task inside `.worktree/` while keeping the root
  directory on `main` eliminates cross-branch contamination during
  concurrent multi-agent development.
- Requiring explicit post-merge branch deletion and worktree pruning
  prevents stale references and disk residue from accumulating.
EOF
)"
```

## 4. Verification, Push, and PR/MR Creation

Once all milestones for the capability are committed and the required test tiers in [docs/testing-strategy.md](testing-strategy.md) pass:

1. **Audit commits and working tree cleanliness:**

   ```bash
   git status --porcelain
   git log --format=fuller main..HEAD
   git diff --name-only main...HEAD
   ```

2. **Push the branch to `origin`:**

   ```bash
   git push -u origin "$BRANCH"
   ```

3. **Open a Pull Request (GitHub) or Merge Request (GitLab) targeting `main`:**

   The PR/MR title must follow English Conventional Commits, and the English description **must** include all five sections below:

   ```markdown
   ## Implementation Plan & Design
   - Architectural decisions, module scope, and milestone breakdown.

   ## Test Plan
   - Selected test tiers (Tier 1 / Tier 2 / Tier 3) with time/compute cost justification.

   ## Test Execution Process
   - Exact commands executed, environment details, and target inputs.

   ## Test Results
   - Pass/fail summary, key metrics (e.g., byte lengths, accuracies, timings).

   ## Test Conclusion
   - Explicit readiness assessment for merging into `main`.
   ```

   Example using GitHub CLI:

   ```bash
   gh pr create \
     --base main \
     --head "$BRANCH" \
     --title "<type>(<scope>): <summary>" \
     --body-file /tmp/pr_body.md
   ```

4. **Merge the PR/MR directly into `main`:**

   ```bash
   gh pr merge --merge --delete-branch
   ```

   *(On GitLab, merge the MR with source branch deletion enabled.)*

## 5. Post-Merge Verification & Zero-Residue Cleanup

Immediately after the PR/MR is merged, return to the root repository directory and execute every cleanup step without exception:

1. **Sync local `main` to the latest `origin/main`:**

   ```bash
   cd /path/to/repo-root
   git fetch origin --prune
   git checkout main
   git pull --ff-only origin main
   ```

2. **Verify the branch is genuinely merged into `main`:**

   ```bash
   git merge-base --is-ancestor "$BRANCH" main && echo "MERGED"
   git log -n 5 --oneline
   ```

3. **Remove the worktree and delete all merged local and remote branches:**

   ```bash
   git worktree remove ".worktree/<capability-slug>"
   git branch -d "$BRANCH"
   git push origin --delete "$BRANCH" 2>/dev/null || true
   git worktree prune
   git fetch origin --prune
   ```

4. **Confirm zero residue:**

   ```bash
   git status --short
   git worktree list
   git branch -a
   ls -la .worktree 2>/dev/null || true
   ```

   If `.worktree/` is now empty, remove the empty directory (`rmdir .worktree 2>/dev/null || true`) or ensure no stale checkout directories remain.

## 6. Multi-Repository Tasks

When a single initiative spans multiple Git repositories:

- Never share a worktree or branch name blindly across repositories without verifying uniqueness in each repository.
- Run Sections 2–5 independently per repository, linking cross-repo PR URLs in each PR's **Implementation Plan & Design** section.
- Complete post-merge verification, branch deletion, worktree removal, and `main` fast-forward sync in **every** touched repository before marking the task complete.
