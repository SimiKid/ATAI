# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Context

Two-person course project for *Advanced Topics in Artificial Intelligence* (UZH, HS26): a conversational agent built in five stages (SPARQL, factual and embedding questions, LLM guardrails, recommendation, RAG), each evaluated separately. The final evaluation tests routing of every question type to the right component. See README.md for the stage table and deadlines.

This is a learning project. Explain the reasoning behind design choices. Before implementing the core logic of a handler, check whether the students want to write it themselves with guidance.

## Hard constraints from the course

- No externally hosted models or AI APIs. Every model must run locally or on Nuvolos.
- Answers must come from the provided datasets, never from online sources or the pretrained knowledge of an LLM. The dataset is deliberately altered, so model knowledge can be wrong.
- The bot must never crash: each message is processed inside error handling, and a failure produces a polite fallback answer instead of an exception.
- The bot serves several chatrooms concurrently; a slow answer in one room must not block the others.
- Speakeasy refuses messages longer than 2000 characters (HTTP 400). `bot.split_message` splits every reply at line breaks; keep replies made of short lines so the split stays readable.
- The chat input turns pasted text into a single line, so user messages must not rely on line breaks.
- Response time is graded. Load heavy resources (graph, embeddings, models) once at startup.
- Stage 2 is graded automatically: follow the course answer formats exactly (e.g. `The factual answer is: X and Y`; embedding answers include the entity type Q-id).
- Every external library and pre-trained model must be declared in the report: add it to docs/libraries.md when introducing it.

## Structure

- `main.py` is the entry point the course runs; it must keep this name and must start the bot. In a submission all other code sits in `additional_files/` (see docs/submission.md and scripts/build_submission.py).
- `speakeasypy/` is the course-provided client library, vendored unmodified. Do not edit it; work around its behaviour in `atai_agent/bot.py`.
- `course_material/` holds local, unversioned copies of course downloads for reference.
- Course data is read from `/space_mounts/atai-hs26/dataset` on Nuvolos (shared with other teams, never written to); derived files go to the cache directory from config.py.

## Code conventions

- Python 3.12+, linted and formatted with ruff (configuration in pyproject.toml). The ruff version is pinned in requirements-dev.txt and .pre-commit-config.yaml; change both together.
- Pre-commit hooks and GitHub Actions (.github/workflows/ci.yml) run the same checks; keep the README in sync when commands change.
- Comments and docstrings in English, professional, explaining intent rather than restating the code. Keep them sparse.
- Use the `logging` module, not `print`, inside the package.
- Paths and credentials come from `atai_agent/config.py` and environment variables, never hard-coded.
- Do not reference Claude or AI assistance in code, comments, commit messages, branch names or pull requests.

## Git workflow

- Never commit to `main` directly. Never push without explicit approval.
- Branch names: `<type>/<short-description>`, type in feat, fix, refactor, docs, test, chore.
- Commit messages: one line, Conventional Commits (`feat: add SPARQL handler`), no emoji, no co-author trailers.
- Changes reach `main` through pull requests reviewed by the other team member.
- Never commit anything under `data/` (except its README), `.env`, model weights or other large files.
