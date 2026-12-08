"""Assemble a Nuvolos submission folder in the structure required by the course.

Usage:
    python scripts/build_submission.py "Project Submission 2"

Produces dist/<name>/ (and a zip of it) containing main.py, requirements.txt,
report.pdf, presentation.pdf, SETUP.md and additional_files/ with the code, the list
of libraries, the record of the installed versions and the documents of the RAG stage.
"Project Submission N" takes the report and the presentation from reports/evalN/;
--report and --presentation name other files. The bot credentials are read from .env
and written into main.py, as the course requires for the online evaluation, together
with the settings of the hand-in (SETTINGS).

The code is copied from the working tree, so the build refuses to run while there
are uncommitted changes: what is submitted must be a commit that can be recovered.
The commit is recorded in additional_files/VERSION and logged when the bot starts.
"""

import argparse
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ["atai_agent", "speakeasypy"]
# Files placed next to main.py, as in the course structure.
TOP_LEVEL_FILES = ["requirements.txt"]
# Files placed in additional_files/, with the name they get there.
EXTRA_FILES = {
    "docs/libraries.md": "libraries.md",
    # The exact versions a run was made with (scripts/freeze_requirements.py).
    "requirements-lock.txt": "requirements-lock.txt",
}
# The documents of the RAG stage (scripts/fetch_rag_documents.py), which the bot reads
# from additional_files/data/rag/: they are not part of the course dataset, and the
# bot must not download them while it runs.
RAG_DOCUMENTS = "data/rag"
CREDENTIALS = ["SPEAKEASY_URL", "SPEAKEASY_USERNAME", "SPEAKEASY_PASSWORD"]
# Settings written into main.py as defaults. The profile is fixed so that the bot loads
# the same chat model on every machine: the handed-in logs and a later run of the
# submission then come from the same models (atai_agent/llm/profile.py).
SETTINGS = {"ATAI_PROFILE": "small"}
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")

# The TAs ask for this first line in main.py when a bot needs a GPU (email of
# 2026-10-18); the bot runs its language model on the Nuvolos Tesla T4.
GPU_HEADER = "#GPU_REQUIRED"

# Commands that run the bot from the submission folder. The course runs the bot in
# the base environment of Nuvolos, so no virtual environment is created.
SETUP_GUIDE = """\
# Setup

Run the bot in the Nuvolos "VS Code, GPU (Tesla T4)" application, or on a computer with
a GPU or Apple silicon.

## Install the requirements

```bash
pip install -r requirements.txt
```

`requirements.txt` gives lower bounds, so that it installs into the base environment of
Nuvolos. `additional_files/requirements-lock.txt` lists the exact versions the bot was
run with.

## Start the bot

```bash
python main.py
```

On Nuvolos the bot finds the course dataset by itself. Elsewhere, place `graph.nt`,
`item_ratings.csv` and `user_ratings.csv` in `additional_files/data/`, or set
`ATAI_DATA_DIR` to their folder. The documents of the RAG stage are in
`additional_files/data/rag/`.

The first start downloads three models from Hugging Face (about 5 GB) unless they are
already cached: Qwen2.5-1.5B-Instruct, bge-small-en-v1.5 and bge-reranker-v2-m3.

`main.py` sets `ATAI_PROFILE=small`, the profile the handed-in logs were produced with:
the same chat model then writes the replies on every machine. A value set in the
environment takes precedence.

## Log

Every message and its reply are written to `additional_files/logs/agent.log`, after
the version of the code and the models in use.
"""


class DirtyWorkingTree(Exception):
    """The working tree has changes that are not committed."""


def main_with_credentials(
    source: str, credentials: dict[str, str], settings: dict[str, str] | None = None
) -> str:
    """Return main.py with the credentials and settings set as environment defaults.

    The lines are inserted before the first import, so they are in place when the
    agent reads its configuration. Values already set in the environment win.
    """
    lines = [
        "# Bot credentials, placed here as the course requires for the online evaluation.",
        "import os",
        *(f"os.environ.setdefault({key!r}, {value!r})" for key, value in credentials.items()),
    ]
    if settings:
        lines.append("# Settings of the hand-in (see SETUP.md).")
        lines.extend(
            f"os.environ.setdefault({key!r}, {value!r})" for key, value in settings.items()
        )
    lines.append("")
    block = "\n".join(lines) + "\n"
    for marker in ("\nimport ", "\nfrom "):
        position = source.find(marker)
        if position != -1:
            position += 1
            return source[:position] + block + source[position:]
    return block + source


def read_credentials(root: Path) -> dict[str, str]:
    values = dotenv_values(root / ".env") if (root / ".env").exists() else {}
    credentials = {key: values[key] for key in CREDENTIALS if values.get(key)}
    missing = [key for key in CREDENTIALS[1:] if key not in credentials]
    if missing:
        print(f"Warning: {', '.join(missing)} not set in .env; the bot cannot log in.")
    return credentials


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    return result.stdout.rstrip()


def source_version(root: Path, allow_dirty: bool = False) -> str:
    """Describe the commit being built, e.g. ``eval-1`` or ``372cd79``.

    Ignored files such as .env and the data are not part of the check.
    """
    try:
        changes = _git(root, "status", "--porcelain")
        description = _git(root, "describe", "--tags", "--always")
        commit = _git(root, "rev-parse", "HEAD")
    except (OSError, subprocess.CalledProcessError) as error:
        if not allow_dirty:
            raise DirtyWorkingTree(
                "Not a git repository, so the built code cannot be traced.\n"
                "Pass --allow-dirty for a test build."
            ) from error
        return "unknown (not built from a git repository)"
    if changes:
        if not allow_dirty:
            raise DirtyWorkingTree(
                f"Uncommitted changes would be submitted:\n{changes}\n"
                "Commit them, or pass --allow-dirty for a test build."
            )
        description += " with uncommitted changes"
    return f"{description} ({commit})"


def evaluation_document(root: Path, name: str, filename: str) -> Path | None:
    """
    The report or presentation of the evaluation a submission is named after.

    "Project Submission 2" takes reports/eval2/<filename>, when the file exists.
    """
    number = re.search(r"(\d+)$", name.strip())
    if number is None:
        return None
    path = root / "reports" / f"eval{number.group(1)}" / filename
    return path if path.is_file() else None


def _copy_if_present(source: Path, destination: Path) -> None:
    if source.exists():
        shutil.copy2(source, destination)
    else:
        print(f"Warning: {source.name} not found, not included.")


def build(
    name: str,
    report: Path | None,
    presentation: Path | None,
    root: Path = ROOT,
    allow_dirty: bool = False,
) -> Path:
    version = source_version(root, allow_dirty)
    target = root / "dist" / name
    if target.exists():
        shutil.rmtree(target)
    additional = target / "additional_files"
    additional.mkdir(parents=True)

    entry_point = (root / "main.py").read_text(encoding="utf-8")
    entry_point = main_with_credentials(entry_point, read_credentials(root), SETTINGS)
    entry_point = f"{GPU_HEADER}\n{entry_point}"
    (target / "main.py").write_text(entry_point, encoding="utf-8")
    (target / "SETUP.md").write_text(SETUP_GUIDE, encoding="utf-8")
    for package in PACKAGES:
        shutil.copytree(root / package, additional / package, ignore=IGNORE)
    for filename in TOP_LEVEL_FILES:
        _copy_if_present(root / filename, target / filename)
    for source_name, filename in EXTRA_FILES.items():
        _copy_if_present(root / source_name, additional / filename)
    documents = root / RAG_DOCUMENTS
    if any(documents.glob("*")):
        shutil.copytree(documents, additional / RAG_DOCUMENTS, ignore=IGNORE)
    else:
        print(f"Warning: no documents in {RAG_DOCUMENTS}, the bot will not answer RAG questions.")
    built_at = datetime.now().isoformat(timespec="seconds")
    (additional / "VERSION").write_text(f"{version}, built {built_at}\n", encoding="utf-8")

    for source, filename in ((report, "report.pdf"), (presentation, "presentation.pdf")):
        source = source or evaluation_document(root, name, filename)
        if source is not None:
            shutil.copy2(source, target / filename)
            print(f"{filename} taken from {source}")
        else:
            print(f"No {filename} given or found in reports/, not included.")

    archive = shutil.make_archive(str(target), "zip", root_dir=target.parent, base_dir=name)
    print(f"Built from {version}\nSubmission folder: {target}\nArchive: {archive}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help='Submission folder name, e.g. "Project Submission 2"')
    parser.add_argument(
        "--report", type=Path, help="Report PDF (default: reports/evalN/report.pdf)"
    )
    parser.add_argument(
        "--presentation",
        type=Path,
        help="Presentation PDF (default: reports/evalN/presentation.pdf)",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Build despite uncommitted changes (test builds only, never for handing in)",
    )
    args = parser.parse_args()
    try:
        build(args.name, args.report, args.presentation, allow_dirty=args.allow_dirty)
    except DirtyWorkingTree as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
