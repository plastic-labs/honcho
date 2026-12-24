---
name: pre-pr
description: Prepare a Honcho change for a pull request to plastic-labs/honcho. Invoke before opening a PR, when drafting a PR body, when asked if a branch is PR-ready, or when filling the pull request template. Checks required tests and docs, then writes Description / Proofs / Fixes.
---

# Pre-PR checklist

Do this after the change works, before anyone opens the GitHub PR. Output is a filled template body — do not create the PR.

The template lives at `.github/pull_request_template.md`. Do not add extra sections.

## 1. Classify the diff

```bash
git diff main...HEAD --stat
```

Pick one primary kind: bug, feature, docs. Then decide layers:

| Surface touched | Required |
| --- | --- |
| `src/` (non-prompt) | unit tests under the matching `tests/` tree |
| deriver / dialectic / dreamer / LLM path | unit + consider live-llm (`tests/live_llm`) |
| queue, config hierarchy, multi-turn, SDK contract | unified (`uv run python -m tests.unified.run`) |
| `/v3` HTTP or deriver queue behavior | `/verify` skill (runtime, not just pytest) |
| a SQL statement on a large table (`documents`, `collections`, `messages`, `queue`, ...) | a case in `tests/integration/test_query_plans.py` if it is hot; a new UPDATE/DELETE of `documents` or `collections` listed in `tests/crud/test_document_write_lock_policy.py`; a race test for a new lock order |
| public API, SDK exports, `config.toml` / settings, mintlify `docs/` | documentation in the matching file |
| an experimental (off-by-default) feature | the audit in the `experimental-features` skill (section 4) |

Skip a layer only with a one-line reason (e.g. "docs-only", "comment-only"). "When appropriate" is not a skip.

Invoke `/verify` when the runtime surface moved. Do not restate that skill here.

Lint/type before claiming tests are green: `uv run ruff check src/` → `uv run basedpyright` → the pytest command for the layer.

## 2. Proofs

Collect evidence that belongs in the PR, not in the commit:

- command + pass/fail for what you ran
- a log snippet, screenshot, or file path that shows the new behavior
- for bugs: the failing case before vs after, if you have it

If `/verify` ran, the proofs *are* that session's output. Do not invent green runs.

## 3. Remove private references

This repo is public, and GitHub keeps the edit history of PR descriptions, so check before you push or post. Keep these out of the code, comments, commit messages, PR title and body, and review comments:

- Linear issue IDs and links
- Sentry issue IDs and links
- Claude session, project or artifact links, including a `Claude-Session:` commit trailer or a PR footer link that a tool adds by default
- internal dashboards, staging hosts, private repos, Slack links, and customer names or data, including in pasted logs and screenshots

Read the added lines and commit messages for them:

```bash
git diff main...HEAD
git log main..HEAD --format=%B
```

Describe the problem in words instead, or link a public GitHub issue. If an unpushed commit message has one, reword it. If it is already pushed, tell the author rather than rewriting shared history.

## 4. Write the body

Fill the description and proofs portion of the pull request description template.
If there is a related GitHub issue, link it with `Fixes #<N>`.
Check the title and body against section 3 before handing them over.
