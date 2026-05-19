import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
UTILS_DIR = REPO_ROOT / "utils"

for path in (str(UTILS_DIR), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)
