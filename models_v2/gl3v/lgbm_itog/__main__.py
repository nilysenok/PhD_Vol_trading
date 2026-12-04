"""python3 -m models_v2.gl3v.lgbm_itog --write | --check [--data-root PATH]

--write пересобирает таблицы в docs/plany/lgbm/itog/; --check собирает в памяти, сравнивает с записанными и ничего не пишет.
Неизвестный флаг — отказ с кодом 2 до любых действий (класс № 212 в).
"""
from __future__ import annotations

import argparse
import csv
import io
import sys

from . import load, tables


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        print(f"ОТКАЗ: {message}; ничего не записано", file=sys.stderr)
        raise SystemExit(2)


def main(argv=None) -> int:
    ap = _Parser(prog="lgbm_itog", allow_abbrev=False)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--data-root", default=None)
    a = ap.parse_args(argv)
    root = load.data_root(a.data_root)
    t = tables.build(root)
    bad = tables.problems(t)
    print(f"корень данных: {root}")
    last = max(r["max_date"] for r in csv.DictReader(io.StringIO(t["ITOG_SUMMARY.csv"])))
    print(f"последняя дата в расчёте: {last} (< 2026-03-02: {last < '2026-03-02'})")
    if bad:
        print("\n".join(bad))
        print(f"ОТКАЗ: красных строк сверки {len(bad)}")
        return 1
    if a.write:
        tables.OUT.mkdir(parents=True, exist_ok=True)
        for name, text in t.items():
            (tables.OUT / name).write_text(text, encoding="utf-8")
        print("записано:", ", ".join(t))
        return 0
    diff = [n for n, text in t.items() if not (tables.OUT / n).exists() or (tables.OUT / n).read_text(encoding="utf-8") != text]
    print("ВСЕ ТАБЛИЦЫ РАВНЫ ЗАПИСАННЫМ; сверка ok" if not diff else "РАСХОЖДЕНИЕ: " + ", ".join(diff))
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
