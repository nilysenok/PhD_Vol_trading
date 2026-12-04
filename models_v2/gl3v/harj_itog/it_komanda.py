"""HARJ-ITOG: командная строка. `--register` (шесть пар теста 2019 до счёта) → `--out` (пересчёт, таблицы, ряды, тексты) ; только чтение: `--check`. Неизвестный флаг — отказ без записи. Потоки задаёт вызывающий (OMP_NUM_THREADS=2)."""
from __future__ import annotations

import sys

from . import it_reg as R


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--register", "--out", "--check"):
        print("usage: python -m models_v2.gl3v.harj_itog.it_komanda --register | --out | --check", file=sys.stderr)
        return 2
    if argv[0] == "--register":
        print("\n".join(R.register_all()))
        return 0
    from . import it_vyhody as V  # noqa: PLC0415

    return V.out() if argv[0] == "--out" else V.check()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
