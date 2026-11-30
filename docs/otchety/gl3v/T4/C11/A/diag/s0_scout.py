"""C11-A, разведка состава единиц C8/C10 h1 (dev; сторож `c9_common.unit`). Пишет только stdout."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/T4/C9/diag"))
import c9_common as C  # noqa: E402

for fn in ("T4C8H1.unit_h1_O.pkl", "T4C10H1.unit_h1_O.pkl"):
    u = C.unit(fn)
    print(fn, "ключи:", list(u.keys()))
    print("  key:", u["key"].shape, list(u["key"].columns), u["key"]["date"].min(), u["key"]["date"].max())
    print("  series:", {k: getattr(v, "shape", None) for k, v in u["series"].items()})
    for k in ("snaps", "meta", "points"):
        if k in u:
            print("  ", k, str(u[k])[:1500])
print("OK s0")
