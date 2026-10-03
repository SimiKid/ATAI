# Submission and deployment

## Required structure (from the Nuvolos assignment templates)

```
Project Submission X/
├── main.py
├── report.pdf
├── presentation.pdf
└── additional_files/
```

- `main.py` must not be renamed. For the online evaluations (stages 1 and 2) the course runs `python main.py`, which has to start the bot and keep it running without crashing.
- From stage 3 on, the templates also accept `main.ipynb` instead of `main.py`; we keep `main.py`.
- All other code goes into `additional_files/`, and imports must work when `main.py` is run.
- Only the latest version handed in before the deadline is graded.

## How this repository maps to it

`scripts/build_submission.py` assembles the folder in `dist/`:

| Submission | Source in the repository |
|---|---|
| `main.py` | `main.py` (adds `additional_files/` to the import path when present) |
| `additional_files/atai_agent/` | `atai_agent/` |
| `additional_files/speakeasypy/` | `speakeasypy/` (vendored course client) |
| `additional_files/requirements.txt` | `requirements.txt` |
| `additional_files/.env` | `.env` (bot credentials, never committed) |
| `report.pdf`, `presentation.pdf` | passed with `--report` and `--presentation` |

```bash
python scripts/build_submission.py "Project Submission 2" \
    --report reports/eval2/main.pdf --presentation reports/eval2/presentation.pdf
```

Before handing in, test the built folder exactly as the course will run it:

```bash
cd "dist/Project Submission 2" && python main.py
```

## Nuvolos environment

- Applications: VS Code (Python 3.13, 4 CPU units, free), JupyterLab (Python 3.12, 1 CPU unit, free), VS Code with a Tesla T4 GPU (0.14 credits per hour, limited credit quota). Develop on the CPU applications and start the GPU one only when a model needs it; stop it afterwards.
- Course data: `/space_mounts/atai-hs26/dataset` (shared with other teams, never write there). `atai_agent/config.py` uses it automatically when it exists.
- Both applications provide a terminal, so the repository can be cloned and updated with git.
