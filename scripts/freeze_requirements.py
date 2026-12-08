"""
Record the exact versions of the installed packages in requirements-lock.txt.

Usage:
    python scripts/freeze_requirements.py

requirements.txt gives lower bounds, so that it installs into the base environment of
Nuvolos next to the packages already there. This record says which versions a run was
made with. Run the script in the environment the bot runs in, on the machine that
produces the logs handed in, and commit the result: scripts/build_submission.py copies
the file into additional_files/.
"""

import platform
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK_FILE = ROOT / "requirements-lock.txt"


def installed_packages() -> str:
    """The output of ``pip freeze`` for the interpreter that runs this script."""
    result = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True
    )
    return result.stdout


def header() -> str:
    """Comment lines that say where and when the versions were recorded."""
    machine = f"Python {platform.python_version()} on {platform.platform()}"
    return (
        "# Versions the bot was run with, recorded by scripts/freeze_requirements.py.\n"
        "# Every package of the environment is listed, development tools included.\n"
        "# Install from requirements.txt: these versions are those of one machine.\n"
        f"# {machine}, {date.today().isoformat()}\n"
    )


def main() -> None:
    LOCK_FILE.write_text(header() + installed_packages(), encoding="utf-8")
    print(f"Wrote {LOCK_FILE}")


if __name__ == "__main__":
    main()
