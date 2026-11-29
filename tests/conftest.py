"""Test-session guard for a macOS-only OpenMP conflict.

On macOS the torch wheel bundles its own libomp.dylib while xgboost/lightgbm link Homebrew's
libomp. Loading both runtimes in one process segfaults or deadlocks (verified with torch 2.11.0 +
xgboost 3.2.0). So on macOS, when a single pytest run would collect the torch-based vision tests
together with the GBM tests, the vision tests are left out and a warning says how to run them:

    uv run --with torch==2.11.0 pytest tests/test_vision.py

Linux (the GPU host) is unaffected; nothing is ignored there.
"""

import importlib.util
import sys
from pathlib import Path

VISION_FILES = {"test_vision.py", "test_mtl.py", "test_final_mtl.py"}  # torch-based tests
_ignored: list[str] = []


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def pytest_ignore_collect(collection_path: Path, config):
    if sys.platform != "darwin" or collection_path.name not in VISION_FILES:
        return None
    if not _torch_available():
        return None  # the module would just skip itself
    args = [Path(a).name for a in config.args]
    only_vision = args and all(a in VISION_FILES or any(v[:-3] in a for v in VISION_FILES)
                               for a in args)
    if only_vision:
        return None
    _ignored.append(collection_path.name)
    return True


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if _ignored:
        terminalreporter.write_sep(
            "=", f"NOT RUN on macOS (OpenMP conflict with xgboost/lightgbm): {', '.join(_ignored)}",
            yellow=True)
        terminalreporter.write_line(
            "Run separately: uv run --with torch==2.11.0 pytest " + " ".join(
                f"tests/{f}" for f in sorted(_ignored)))
