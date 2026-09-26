# ATAI Conversational Agent

Conversational agent for the *Advanced Topics in Artificial Intelligence* course (UZH, HS26). The agent answers questions about movies from a provided knowledge graph, recommends movies, refuses unsafe or out-of-scope requests, and answers questions on AI ethics and regulation through retrieval-augmented generation. It talks to users through the Speakeasy platform and is deployed on Nuvolos.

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
atai_agent/          Python package with the agent
  bot.py             Speakeasy connection and chatroom loop
  router.py          Classifies each message and dispatches it to a handler
  config.py          Paths and settings read from environment variables
  handlers/          One module per capability (SPARQL, factual, embeddings, guardrails, recommender, RAG)
  kg/                Knowledge graph loading, caching and entity lookup
data/                Datasets from Nuvolos (not versioned, see data/README.md)
docs/                Design notes and the list of libraries used
notebooks/           Exploration and prototyping
reports/             LaTeX reports and slides for each evaluation
tests/               Tests, including the sample questions of each stage
```

## Setup

Requires Python 3.10 or later (to be aligned with the Nuvolos environment).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env   # then fill in the bot credentials
```

Place the dataset files in `data/` (see `data/README.md`), or point `ATAI_DATA_DIR` to their location.

## Running the agent

```bash
python -m atai_agent
```

The Speakeasy integration is not implemented yet; it will be built on the client library provided on OLAT.

## Development workflow

- `main` always holds a working version of the agent. Nobody commits to it directly.
- Work happens on short-lived branches named `<type>/<short-description>`, e.g. `feat/sparql-handler` or `fix/empty-answer`.
- Every change goes through a pull request reviewed by the other team member.
- Commit messages are one line and follow Conventional Commits: `feat: add SPARQL handler`, `fix: handle empty query results`.
- Each submission is tagged (`eval-1`, `eval-2`, ...) so the exact submitted code can always be recovered.

Before opening a pull request:

```bash
ruff check . && ruff format --check . && pytest
```

## Deployment on Nuvolos

The code is uploaded to Nuvolos by hand. Build an archive of the tracked files of a tag or commit (data and credentials are excluded automatically because they are not versioned):

```bash
git archive --format=zip --output=atai-agent-eval-2.zip eval-2
```

Upload the archive to the Nuvolos workspace and to the assignment section. The same archive serves as the OLAT code submission.

## Team

- Simone
- Titouan
