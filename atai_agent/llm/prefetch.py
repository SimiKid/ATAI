"""
Reads the files of the language model and of its libraries before they are needed.

On Nuvolos the Python packages and the model cache sit on network storage. Right
after the app starts, nothing is in the operating system's file cache, and a cold
start spent about five minutes loading the model, of which only 39 seconds went to
the weights. Reading the files ahead with several threads, while the knowledge graph
loads, fills the file cache, so that the import of torch and the model load that
follow read from memory.

The reading runs in a separate process. In the bot's process, each read would have to
take the interpreter lock back from the graph parser, which holds it for up to five
milliseconds at a time: on a laptop, 21,000 files took as long as the whole graph.
The process runs this file as a script, so it needs nothing but the standard library.
"""

import importlib.util
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Iterable
from pathlib import Path

logger = logging.getLogger(__name__)

# The packages that loading the model reads: torch and its CUDA libraries (the
# "nvidia" namespace package), transformers and the libraries it loads the model with.
PACKAGES = ("torch", "nvidia", "transformers", "tokenizers", "safetensors")
# Several reads in flight are faster than one on network storage.
READERS = 8
CHUNK_BYTES = 4 * 1024 * 1024


def start_prefetch(model_id: str, cache_dir: Path | None) -> None:
    """Read the files of PACKAGES, then those of the cached model, in another process."""
    # -P keeps this file's folder off the module path of the script.
    script = str(Path(__file__).resolve())
    command = [sys.executable, "-P", script, model_id, str(cache_dir or "")]
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
    )
    threading.Thread(target=_log_outcome, args=(process,), name="prefetch", daemon=True).start()


def _log_outcome(process: subprocess.Popen) -> None:
    output, _ = process.communicate()
    if process.returncode == 0:
        logger.info("%s", output.strip())
    else:
        logger.warning("Pre-reading the model files failed with exit code %s", process.returncode)


def package_files(packages: Iterable[str]) -> list[Path]:
    """The files of the installed ``packages``, largest first, without importing them."""
    files = []
    for name in packages:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            spec = None
        if spec is None or not spec.submodule_search_locations:
            continue
        for location in spec.submodule_search_locations:
            files.extend(_files_under(Path(location)))
    return [path for _, path in sorted(((_size(p), p) for p in files), reverse=True)]


def model_files(model_id: str, cache_dir: Path | None) -> list[Path]:
    """The cached files of ``model_id`` in the Hugging Face cache (empty when not cached)."""
    folder = _hub_cache(cache_dir) / ("models--" + model_id.replace("/", "--")) / "blobs"
    return sorted(_files_under(folder)) if folder.is_dir() else []


def _hub_cache(cache_dir: Path | None) -> Path:
    if cache_dir is not None:
        return cache_dir
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    return Path(home) / "hub"


def _files_under(folder: Path) -> list[Path]:
    return [Path(root) / name for root, _, names in os.walk(folder) for name in names]


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def read_files(files: list[Path], readers: int = READERS) -> int:
    """Read ``files`` with ``readers`` threads, discarding the data; returns the bytes read."""
    work: queue.SimpleQueue[Path | None] = queue.SimpleQueue()
    for path in files:
        work.put(path)
    totals = [0] * readers
    threads = []
    for index in range(readers):
        work.put(None)
        thread = threading.Thread(target=_read_all, args=(work, totals, index))
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    return sum(totals)


def _read_all(work: queue.SimpleQueue, totals: list[int], index: int) -> None:
    buffer = bytearray(CHUNK_BYTES)
    while (path := work.get()) is not None:
        try:
            with open(path, "rb", buffering=0) as file:
                while count := file.readinto(buffer):
                    totals[index] += count
        except OSError:
            # A file that cannot be read now is either not needed or fails later with
            # a clearer error.
            continue


def main(arguments: list[str]) -> None:
    """Script entry: ``prefetch.py MODEL_ID [CACHE_DIR]``; prints a one-line summary."""
    # The bot's own work comes first on a single core.
    os.nice(10)
    started = time.perf_counter()
    cache_dir = Path(arguments[1]) if len(arguments) > 1 and arguments[1] else None
    files = package_files(PACKAGES) + model_files(arguments[0], cache_dir)
    count = read_files(files)
    print(
        f"Pre-read {count / 1e9:.1f} GB in {len(files)} files "
        f"in {time.perf_counter() - started:.1f}s"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
