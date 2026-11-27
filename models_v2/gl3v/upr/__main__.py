"""python3 -W ignore -m models_v2.gl3v.upr (--run | --write | --check): расчёт рядов (с регистрацией до счёта), запись отчёта, проверка отчёта."""
from __future__ import annotations

import argparse
import sys


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(prog="upr", description=__doc__, allow_abbrev=False)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", action="store_true", help="регистрация всех пар, затем расчёт рядов U (готовые не пересчитываются)")
    g.add_argument("--write", action="store_true", help="пересобрать U_REPORT.md, U_TABLE.csv, U_META.json из рядов; N программы фиксируется")
    g.add_argument("--check", action="store_true", help="сверить отчёт с пересборкой из рядов (ничего не пишет)")
    a = ap.parse_args(argv)  # неизвестный флаг — отказ до любого действия
    if a.run:
        from models_v2.gl3v.upr import calc
        calc.run()
        return 0
    from models_v2.gl3v.upr import report
    return report.write() if a.write else report.check()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
