"""T1 цикл 10: отчёты C10_DEV.md и C10_FULL.md из таблиц снимка; `--write` пишет, `--check` сверяет и ничего не пишет, живой реестр не читает.

python3 -W ignore -m models_v2.gl3v.t1c10.c10_report --write | --check   (неизвестный флаг — отказ без записи)"""
from __future__ import annotations

import sys

from . import c10_spec as S, c10_text as TX


def outputs() -> dict:
    out = {}
    if (S.DOCS / "dev_variants.csv").exists():
        out[S.DOCS / "C10_DEV.md"] = TX.dev_text()
    if (S.DOCS / "full_simp_rows.csv").exists():
        out[S.DOCS / "C10_FULL.md"] = TX.full_text()
    return out


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    out = outputs()
    if argv == ["--write"]:
        for f, t in out.items():
            f.write_text(t, encoding="utf-8")
        return 0
    ok = bool(out) and all(f.exists() and f.read_text(encoding="utf-8") == t for f, t in out.items())
    print("OK" if ok else "РАСХОЖДЕНИЕ отчёта C10 с таблицами")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
