"""HARJ-OKNO: `python3 -m models_v2.gl3v.harj_okno --all` — счёт семи окон и запись выходов; `--check` — пересчёт и сверка с файлами БЕЗ записи (код 1 при расхождении). Другой аргумент — отказ без записи.
Потоки задаёт вызывающий (OMP_NUM_THREADS=2)."""
from __future__ import annotations

import sys


def main(argv: list) -> int:
    if argv not in (["--all"], ["--check"]):
        print("использование: python3 -m models_v2.gl3v.harj_okno --all | --check", file=sys.stderr)
        return 2
    from . import ok_vyhody as V  # noqa: PLC0415

    return V.out() if argv == ["--all"] else V.check()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
