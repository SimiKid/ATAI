# ATAI Conversational Agent

Conversational agent for the *Advanced Topics in Artificial Intelligence* course (UZH, HS26). The agent answers questions about movies from a provided knowledge graph, recommends movies, refuses unsafe or out-of-scope requests, and answers questions on AI ethics and regulation through retrieval-augmented generation. It communicates with users through the Speakeasy platform and is deployed on Nuvolos.

## Project stages

| Stage | Capability | Evaluation | Deadline (08:00 Zurich) | Weight |
|---|---|---|---|---|
| 1 | SPARQL queries over the knowledge graph | Online | 2026-10-07 | not graded |
| 2 | Factual and embedding questions | Online | 2026-10-21 | 20% |
| 3 | Open-weight LLM with safety guardrails | In person | 2026-11-11 | 20% |
| 4 | Conversational movie recommendation | In person | 2026-11-25 | 30% |
| 5 | RAG on AI ethics and regulation, question routing | In person | 2026-12-09 | 30% |

Stages 2 to 5 also require a report (2 pages of text plus 1 page of figures) and a 4-slide presentation.

## Repository layout

```
main.py              Entry point run by the course (python main.py)
atai_agent/          Python package with the agent
  bot.py             Speakeasy connection, one worker thread per answer, reconnection
  router.py          Classifies each message and dispatches it to a handler
  config.py          Paths and settings read from environment variables
  handlers/          One module per capability (SPARQL, factual, embeddings, guardrails, recommender, RAG)
  kg/                Knowledge graph loading, caching and entity lookup
  nlu/               Question parsing: entity linking, relation detection, answer direction
  llm/               Open-weight chat model run in-process with Hugging Face transformers
speakeasypy/         Speakeasy client library provided by the course (vendored, unmodified)
scripts/             Tooling, e.g. build_submission.py
data/                Local data and caches (not versioned, see data/README.md)
docs/                Submission process, libraries used, design notes
notebooks/           Exploration and prototyping
reports/             LaTeX reports and slides for each evaluation
tests/               Tests, including the sample questions of each stage
```

## Setup

Requires Python 3.12 or later (Nuvolos provides 3.12 and 3.13).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
pre-commit install
```

`.env` holds the bot credentials and is never committed. `pre-commit install` enables the checks that run at every commit.

On Nuvolos the course data in `/space_mounts/atai-hs26/dataset` is used automatically. Elsewhere, the files are read from `data/` or from the directory set in `ATAI_DATA_DIR` (see `data/README.md`).

## Running the agent

```bash
python main.py
```

At startup the bot loads the knowledge graph into memory, which takes about a minute, and only then logs in. It uses the credentials from `.env`, answers messages in all its chatrooms and reconnects automatically if the connection drops or goes silent. After every reconnect it also answers the messages that arrived in the meantime. Conversations are logged to the console and to `logs/agent.log`. Ctrl+C stops the bot.

### Language model

`atai_agent/llm/` runs an open-weight chat model in the bot process (default `Qwen/Qwen2.5-1.5B-Instruct`, about 3 GB). The weights are downloaded into `data/processed/huggingface/` on first use, unless `HF_HOME` is set. The model, device, precision and time limit are set with the `ATAI_LLM_*` variables listed in `.env.example`. When the model is disabled or cannot be loaded, `load_language_model()` returns `None` and the agent answers without it. To measure load time, memory and latency on a machine:

```bash
python scripts/llm_latency.py --runs 10
```

## Development workflow

- `main` always holds a working version of the agent and receives no direct commits.
- Work happens on short-lived branches named `<type>/<short-description>`, e.g. `feat/sparql-handler` or `fix/empty-answer`.
- Every change goes through a pull request reviewed by the other team member.
- Commit messages are one line and follow Conventional Commits: `feat: add SPARQL handler`, `fix: handle empty query results`.
- Each submission is tagged (`eval-1`, `eval-2`, ...) so the exact submitted code can always be recovered.

Checks:

- `pre-commit` runs ruff and basic file checks on every commit, once enabled with `pre-commit install`.
- GitHub Actions runs lint, formatting, the unit tests and a submission build on every pull request and on `main`, with Python 3.12 and 3.13. A pull request is merged only when these checks pass.

The same checks can be run locally:

```bash
ruff check . && ruff format --check . && pytest
```

Tests marked `integration` run the course sample questions against the full knowledge graph. They take about a minute and are skipped when the graph file is absent; `pytest -m "not integration"` leaves them out.

## Submission and deployment

The course expects a folder with `main.py`, `requirements.txt`, `report.pdf`, `presentation.pdf` and `additional_files/`. It is built from the tagged commit on `main`, with the report and the presentation of `reports/eval2/`. The script refuses uncommitted changes, records the commit in `additional_files/VERSION` and adds a `SETUP.md` with the commands that run the bot:

```bash
python scripts/build_submission.py "Project Submission 2"
```

Details, the Nuvolos environment and a pre-submission check are in `docs/submission.md`.

## Team

- Simone
- Titouan
