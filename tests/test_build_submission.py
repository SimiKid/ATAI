"""Build of the submission folder, run against a small throwaway git repository."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "build_submission.py"
_spec = importlib.util.spec_from_file_location("build_submission", SCRIPT)
build_submission = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_submission)


def git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path) -> Path:
    """A minimal copy of the project layout, committed and tagged."""
    root = tmp_path / "repo"
    for path, content in {
        "main.py": "print('bot')\n",
        "atai_agent/__init__.py": "",
        "speakeasypy/__init__.py": "",
        "requirements.txt": "rdflib\n",
        ".gitignore": ".env\ndist/\n",
    }.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(content, encoding="utf-8")
    (root / ".env").write_text("SPEAKEASY_USERNAME=bot\n", encoding="utf-8")
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "initial")
    git(root, "tag", "eval-1")
    return root


def test_build_has_the_structure_required_by_the_course(repo, tmp_path):
    report = tmp_path / "r.pdf"
    report.write_bytes(b"%PDF")
    target = build_submission.build("Project Submission 1", report, None, root=repo)
    files = {str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()}
    assert files == {
        "main.py",
        "report.pdf",
        "additional_files/.env",
        "additional_files/requirements.txt",
        "additional_files/VERSION",
        "additional_files/atai_agent/__init__.py",
        "additional_files/speakeasypy/__init__.py",
    }
    assert (target.parent / "Project Submission 1.zip").is_file()


def test_build_records_the_tag_of_the_commit(repo):
    target = build_submission.build("S", None, None, root=repo)
    assert (target / "additional_files" / "VERSION").read_text().startswith("eval-1 (")


def test_build_refuses_uncommitted_changes(repo):
    (repo / "main.py").write_text("print('changed')\n", encoding="utf-8")
    with pytest.raises(build_submission.DirtyWorkingTree, match="main.py"):
        build_submission.build("S", None, None, root=repo)
    assert not (repo / "dist").exists()


def test_build_with_allow_dirty_marks_the_version(repo):
    (repo / "main.py").write_text("print('changed')\n", encoding="utf-8")
    target = build_submission.build("S", None, None, root=repo, allow_dirty=True)
    assert "uncommitted changes" in (target / "additional_files" / "VERSION").read_text()


def test_ignored_files_do_not_count_as_changes(repo):
    (repo / ".env").write_text("SPEAKEASY_PASSWORD=changed\n", encoding="utf-8")
    build_submission.build("S", None, None, root=repo)
