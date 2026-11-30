"""Снимок sha256 всех файлов docs/otchety/gl3v/ (Р7-W8): `snap_w8.py snap OUT.json` пишет снимок, `snap_w8.py diff A.json B.json` печатает изменённые/новые/удалённые."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "docs/otchety/gl3v"
SKIP = {"REESTR.csv.lock", "ZAPUSKI.csv.lock"}


def snap() -> dict:
    out = {}
    for p in sorted(BASE.rglob("*")):
        if p.is_file() and p.name not in SKIP and "__pycache__" not in p.parts:
            out[str(p.relative_to(BASE))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def main(a: list) -> int:
    if a[0] == "snap":
        Path(a[1]).write_text(json.dumps(snap(), indent=0, sort_keys=True), encoding="utf-8")
        print("файлов:", len(json.loads(Path(a[1]).read_text(encoding="utf-8"))))
        return 0
    x, y = (json.loads(Path(f).read_text(encoding="utf-8")) for f in a[1:3])
    ch = sorted(k for k in x if k in y and x[k] != y[k])
    new, gone = sorted(set(y) - set(x)), sorted(set(x) - set(y))
    for k in ch:
        print("M", k, x[k][:12], y[k][:12])
    for k in new:
        print("A", k, y[k][:12])
    for k in gone:
        print("D", k, x[k][:12])
    print(f"изменено {len(ch)}, добавлено {len(new)}, удалено {len(gone)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
