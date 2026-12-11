"""Path helpers for running experiment scripts directly from the repository."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent

for search_path in (PROJECT_ROOT / 'src', SCRIPT_DIR):
    sys.path.insert(0, str(search_path))


def source_path(relative_path: str) -> Path:
    return PROJECT_ROOT / relative_path
