# Submission and deployment

## Required structure (from the Nuvolos assignment templates)

```
Project Submission X/
├── main.py
├── requirements.txt
├── report.pdf
├── presentation.pdf
└── additional_files/
```

- `main.py` must not be renamed. For the online evaluations (stages 1 and 2) the course runs `python main.py`, which has to start the bot and keep it running without crashing.
- From stage 3 on, the templates also accept `main.ipynb` instead of `main.py`; this project keeps `main.py`.
- All other code goes into `additional_files/`, and imports must work when `main.py` is run.
- Only the latest version handed in before the deadline is graded.

## Mapping from the repository

`scripts/build_submission.py` assembles the folder in `dist/`:

| Submission | Source in the repository |
|---|---|
| `main.py` | `main.py` with the bot credentials from `.env` and the profile of the hand-in (`ATAI_PROFILE=small`) written in as environment defaults (adds `additional_files/` to the import path when present) |
| `SETUP.md` | written by the script: commands to install the requirements into the base environment and start the bot, where the data is read from, the models downloaded at the first start and the place of the log |
| `additional_files/atai_agent/` | `atai_agent/` |
| `additional_files/speakeasypy/` | `speakeasypy/` (vendored course client) |
| `requirements.txt` | `requirements.txt` |
| `additional_files/libraries.md` | `docs/libraries.md`, the libraries and models the report declares |
| `additional_files/requirements-lock.txt` | `requirements-lock.txt`, the exact versions of the environment the bot was run in (`scripts/freeze_requirements.py`) |
| `additional_files/data/rag/` | `data/rag/`, the documents of the RAG stage (`scripts/fetch_rag_documents.py`), copied from the working tree since `data/` is not versioned |
| `additional_files/VERSION` | written by the script: tag and commit the build comes from |
| `report.pdf`, `presentation.pdf` | `reports/evalN/report.pdf` and `reports/evalN/presentation.pdf` for "Project Submission N", or the files passed with `--report` and `--presentation` |

The script copies the working tree, so it refuses to run while there are uncommitted changes (`--allow-dirty` overrides this for a test build, never for handing in). The bot logs the content of `VERSION` at startup.

`requirements.txt` keeps lower bounds, so that it installs into the base environment of Nuvolos. `requirements-lock.txt` records the versions of one environment: run `python scripts/freeze_requirements.py` on the machine that produces the logs handed in, in the environment the bot runs in, and commit the file before the build.

The profile is written into `main.py` so that the logs handed in and a later run of the submission come from the same chat model on every machine (`atai_agent/llm/profile.py` would otherwise choose the larger model on a machine with enough memory). The interaction log of a run is `additional_files/logs/agent.log`.

## Handing in

1. Merge the stage's pull request into `main`, then tag the merge result:
   ```bash
   git switch main && git pull
   git tag eval-2 && git push origin eval-2
   ```
2. Build:
   ```bash
   python scripts/build_submission.py "Project Submission 2"
   ```
   The output must name `reports/eval2/report.pdf` and `reports/eval2/presentation.pdf`, and say `Built from eval-2 (...)`.
3. Run the built folder the way the course runs it, then stop it with Ctrl+C:
   ```bash
   cd "dist/Project Submission 2" && python main.py
   ```
4. Build again (step 2), so the logs of the test run are not handed in.
5. On Nuvolos, copy the folder into the assignment folder of the same name and hand it in from the assignment page:
   ```bash
   cp -R "dist/Project Submission 2/." "/files/Project Submission 2/"
   ```
   The zip in `dist/` is the code upload for OLAT. Both contain the bot credentials and are shared with the course only.
6. The course starts the bot in the base Python environment of Nuvolos, so every requirement must be installed there. In the VS Code application:
   ```bash
   pip install -r "/files/Project Submission 2/requirements.txt"
   cd "/files/Project Submission 2" && python main.py
   ```
   The bot must log in and answer a question from the human account within the 3 minutes the course allows for startup. Stop it with Ctrl+C and remove `logs/` afterwards.

## Nuvolos environment

- Applications: VS Code (Python 3.13, 4 CPU units, free), JupyterLab (Python 3.12, 1 CPU unit, free), VS Code with a Tesla T4 GPU (0.14 credits per hour, limited credit quota). Development runs on the CPU applications; the GPU application is started only when a model needs it and stopped afterwards.
- Course data: `/space_mounts/atai-hs26/dataset` (shared with other teams, read-only use). `atai_agent/config.py` selects it automatically when it exists.
- Both applications provide a terminal, so the repository can be cloned and updated with git.
