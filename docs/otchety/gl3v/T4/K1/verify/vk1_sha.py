"""Р8c-VK1, G7: sha256 проверенных объектов и сверка со «Строками для реестра» в `VERIFY_K1.md` (только чтение)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
OBJ = {f"T4K1H{h}.{i}.{s}_h{h}.parquet": ROOT / f"data/regen/gl3v/T4/T4K1H{h}.{i}.{s}_h{h}.parquet" for h in (1, 5, 22) for i, s in (("K1", "dev"), ("K1", "full"), ("X.LGBM", "full"))}
OBJ |= {n: ROOT / "docs/otchety/gl3v/T4/K1" / n for n in ("K1_DEV.md", "K1_R1.csv", "K1_FULL.md", "K1_FULL.csv")}
VER = ROOT / "docs/otchety/gl3v/VERIFY_K1.md"


def main() -> int:
    sha = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in OBJ.items()}
    for k, v in sha.items():
        print(f"{k},{v}")
    if not VER.exists():
        print("VERIFY_K1.md нет — только печать")
        return 1
    lines = [ln for ln in VER.read_text(encoding="utf-8").splitlines() if ln.count(",") >= 4 and ln.split(",")[0].strip('"') in sha]
    got = {ln.split(",")[0].strip('"'): ln.split(",")[2] for ln in lines}
    bad = [k for k in sha if got.get(k) != sha[k]]
    print(f"строк реестра {len(lines)}, объектов {len(sha)}, расхождений sha {len(bad)}: {bad}")
    print("G7 OK" if not bad and len(lines) == len(sha) else "G7 FAIL")
    return 0 if not bad and len(lines) == len(sha) else 1


if __name__ == "__main__":
    sys.exit(main())
