"""Entry point of the chatbot, started with ``python main.py``."""

import sys
from pathlib import Path

# In a submission the packages are located in additional_files/.
_ADDITIONAL_FILES = Path(__file__).resolve().parent / "additional_files"
if _ADDITIONAL_FILES.is_dir():
    sys.path.insert(0, str(_ADDITIONAL_FILES))

from atai_agent.__main__ import main  # noqa: E402

if __name__ == "__main__":
    main()
