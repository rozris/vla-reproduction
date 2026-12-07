"""Reject a completed Oracle study trial if its historical synchronous control differs."""

import sys
from pathlib import Path
from gate_future import legacy_match, read

if __name__ == "__main__":
    folder, reference = map(Path, sys.argv[1:])
    cfg = read(folder / "configuration.json")
    legacy_match(folder, reference, 0, cfg["task"], cfg["trial"])
