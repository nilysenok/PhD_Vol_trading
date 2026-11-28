"""`python3 -m models_v2.gl3v.tab3 --write | --check`: таблицы главы 3 из сохранённых рядов (Р4-TAB3). Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import sys

from . import chk, render, snap as S, spec
from .readers import Inputs


def _write() -> int:
    snap = S.build()
    out = render.build(snap, Inputs())
    S.write(snap)
    for name, text in out.items():
        (spec.TAB / name).write_text(text, encoding="utf-8")
    print(f"записано файлов: {len(out)} + снимок {spec.SNAPSHOT.name}")
    return 0


def _check() -> int:
    bad = chk.scan_package()
    snap = S.read()
    bad += S.verify(snap)
    if not bad:
        for name, text in render.build(snap, Inputs()).items():
            p = spec.TAB / name
            if not p.exists() or p.read_text(encoding="utf-8") != text:
                bad.append(f"расходится с пересборкой: {name}")
    print("\n".join(bad) if bad else "OK: выходы совпали с пересборкой по снимку")
    return 1 if bad else 0


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print(f"отказ: ожидается ровно один флаг --write или --check, получено {argv}; ничего не записано")
        return 2
    return _write() if argv[0] == "--write" else _check()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
