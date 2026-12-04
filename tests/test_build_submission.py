"""Build of the submission folder, run against a small throwaway git repository."""

import importlib.util
import re
import subprocess
import zipfile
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
        "requirements-lock.txt": "rdflib==7.6.0\n",
        "docs/libraries.md": "# Libraries and models\n",
        ".gitignore": ".env\ndist/\n",
    }.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(content, encoding="utf-8")
    (root / ".env").write_text(
        "SPEAKEASY_USERNAME=bot\nSPEAKEASY_PASSWORD=secret\n", encoding="utf-8"
    )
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
        "requirements.txt",
        "SETUP.md",
        "report.pdf",
        "additional_files/libraries.md",
        "additional_files/requirements-lock.txt",
        "additional_files/VERSION",
        "additional_files/atai_agent/__init__.py",
        "additional_files/speakeasypy/__init__.py",
    }
    with zipfile.ZipFile(target.parent / "Project Submission 1.zip") as archive:
        assert {f"Project Submission 1/{name}" for name in files} <= set(archive.namelist())


def test_build_includes_the_documents_of_the_rag_stage(repo):
    # data/ is ignored by git: the documents are copied from the working tree.
    (repo / ".gitignore").write_text(".env\ndist/\ndata/\n", encoding="utf-8")
    git(repo, "commit", "-q", "-am", "ignore data")
    (repo / "data/rag").mkdir(parents=True)
    (repo / "data/rag/ai_act.html").write_text("<html></html>", encoding="utf-8")
    target = build_submission.build("Project Submission 5", None, None, root=repo)
    assert (target / "additional_files/data/rag/ai_act.html").is_file()


def test_build_includes_the_commands_to_run_the_bot(repo):
    target = build_submission.build("S", None, None, root=repo)
    setup = (target / "SETUP.md").read_text(encoding="utf-8")
    assert re.findall(r"```bash\n(.*?)\n```", setup, flags=re.DOTALL) == [
        "pip install -r requirements.txt",
        "python main.py",
    ]
    # The guide refers to these files relative to the submission folder.
    assert (target / "main.py").is_file()
    assert (target / "requirements.txt").is_file()
    assert "additional_files/requirements-lock.txt" in setup
    assert (target / "additional_files/requirements-lock.txt").is_file()


def test_build_takes_the_documents_of_the_evaluation_it_is_named_after(repo):
    for filename in ("report.pdf", "presentation.pdf"):
        path = repo / "reports" / "eval2" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"%PDF " + filename.encode())
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "documents")
    target = build_submission.build("Project Submission 2", None, None, root=repo)
    assert (target / "report.pdf").read_bytes() == b"%PDF report.pdf"
    assert (target / "presentation.pdf").read_bytes() == b"%PDF presentation.pdf"
    # A submission without a number, or of another evaluation, takes none of them.
    for name in ("S", "Project Submission 3"):
        target = build_submission.build(name, None, None, root=repo)
        assert not (target / "report.pdf").exists()


def test_build_writes_the_credentials_into_main(repo):
    target = build_submission.build("S", None, None, root=repo)
    entry_point = (target / "main.py").read_text(encoding="utf-8")
    assert "os.environ.setdefault('SPEAKEASY_USERNAME', 'bot')" in entry_point
    assert "os.environ.setdefault('SPEAKEASY_PASSWORD', 'secret')" in entry_point
    assert entry_point.endswith("print('bot')\n")
    # The submission folder must not rely on a .env file.
    assert not (target / "additional_files" / ".env").exists()


def test_build_fixes_the_profile_of_the_hand_in(repo):
    target = build_submission.build("S", None, None, root=repo)
    entry_point = (target / "main.py").read_text(encoding="utf-8")
    assert "os.environ.setdefault('ATAI_PROFILE', 'small')" in entry_point
    # The guide names the value main.py sets.
    assert "ATAI_PROFILE=small" in (target / "SETUP.md").read_text(encoding="utf-8")


def test_built_main_starts_with_the_gpu_header_and_compiles(repo):
    target = build_submission.build("S", None, None, root=repo)
    entry_point = (target / "main.py").read_text(encoding="utf-8")
    assert entry_point.splitlines()[0] == "#GPU_REQUIRED"
    compile(entry_point, str(target / "main.py"), "exec")
    assert "Tesla T4" in (target / "SETUP.md").read_text(encoding="utf-8")


def test_credentials_are_inserted_before_the_first_import():
    source = '"""Entry point."""\n\nimport sys\n\nfrom atai_agent import main\n'
    result = build_submission.main_with_credentials(
        source, {"SPEAKEASY_USERNAME": "bot"}, {"ATAI_PROFILE": "small"}
    )
    assert result.index("os.environ.setdefault") < result.index("import sys")
    assert result.index("'ATAI_PROFILE'") < result.index("import sys")
    assert result.startswith('"""Entry point."""')
    assert result.endswith("from atai_agent import main\n")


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
