"""
Assemble a Nuvolos submission folder in the structure required by the course.

Usage:
    python scripts/build_submission.py "Project Submission 2" \
        --report reports/eval2/main.pdf --presentation reports/eval2/presentation.pdf

Produces dist/<name>/ (and a zip of it) containing main.py, report.pdf,
presentation.pdf and additional_files/ with the code, requirements and .env.
"""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ["atai_agent", "speakeasypy"]
EXTRA_FILES = ["requirements.txt", ".env"]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")


def build(name: str, report: Path | None, presentation: Path | None) -> Path:
    target = ROOT / "dist" / name
    if target.exists():
        shutil.rmtree(target)
    additional = target / "additional_files"
    additional.mkdir(parents=True)

    shutil.copy2(ROOT / "main.py", target / "main.py")
    for package in PACKAGES:
        shutil.copytree(ROOT / package, additional / package, ignore=IGNORE)
    for filename in EXTRA_FILES:
        source = ROOT / filename
        if source.exists():
            shutil.copy2(source, additional / filename)
        else:
            print(f"Warning: {filename} not found, not included.")

    for source, filename in ((report, "report.pdf"), (presentation, "presentation.pdf")):
        if source is not None:
            shutil.copy2(source, target / filename)
        else:
            print(f"Note: no {filename} given.")

    archive = shutil.make_archive(str(target), "zip", root_dir=target.parent, base_dir=name)
    print(f"Submission folder: {target}\nArchive: {archive}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help='Submission folder name, e.g. "Project Submission 2"')
    parser.add_argument("--report", type=Path, help="Compiled report PDF")
    parser.add_argument("--presentation", type=Path, help="Presentation PDF")
    args = parser.parse_args()
    build(args.name, args.report, args.presentation)


if __name__ == "__main__":
    main()
