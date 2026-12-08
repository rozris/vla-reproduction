import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = HERE.parent / "spatial10-multimodel-batch"
sys.path.extend(map(str, [BASELINE, ROOT / "openvla-oft", ROOT / "LIBERO",
                          HERE.parent / "simplified-time-control"]))
