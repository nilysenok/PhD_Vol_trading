"""T1 цикл 9: отчёты C9_DEV.md и C9_FULL.md из таблиц снимка; `--write` пишет, `--check` сверяет и ничего не пишет, живой реестр не читает.

python3 -W ignore -m models_v2.gl3v.t1c9.c9_report --write | --check   (неизвестный флаг — отказ без записи)"""
from __future__ import annotations

import sys

from . import c9_spec as S, c9_text as TX


def outputs() -> dict:
    """{файл: текст}: C9_DEV.md — если есть таблицы dev; C9_FULL.md — если есть таблицы full вариантов или справочной строки HAR-C."""
    out = {}
    if (S.DOCS / "dev_variants.csv").exists():
        out[S.DOCS / "C9_DEV.md"] = TX.dev_text()
    if (S.DOCS / "full_variants.csv").exists() or (S.DOCS / "harc_full.csv").exists():
        out[S.DOCS / "C9_FULL.md"] = TX.full_text()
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
    print("OK" if ok else "РАСХОЖДЕНИЕ отчёта C9 с таблицами")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
