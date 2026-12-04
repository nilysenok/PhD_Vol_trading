"""ЕДИНАЯ команда отчёта круга и открытия full для ВСЕХ ступеней (прежних, Т13 и круга 2 — Т14, Т6_14), пять форм:

  python3 -m models_v2.gl3v.xgbtik.st8_otchet --suhoj --stupeni T6_14u75                 (только dev; ничего не открывает)
  python3 -m models_v2.gl3v.xgbtik.st8_otchet --check --krug N
  python3 -m models_v2.gl3v.xgbtik.st8_otchet --peresobrat --krug N
  python3 -m models_v2.gl3v.xgbtik.st8_otchet --otkryt --stupeni A,B --krug N --da "<решение владельца с датой>"   (ТОЛЬКО по команде)

Регистрирует имена ступеней круга 2 (для P4 — число входов 4 в таблице выбора) и вызывает `st7_otchet.main` (→ `st6_otchet.main` → `otchet_run.main`).
"""
from __future__ import annotations

import sys

from . import st7_otchet, st8_stages


def main(argv=None) -> int:
    st8_stages.register()
    return st7_otchet.main(argv)


if __name__ == "__main__":
    sys.exit(main())
