"""ЕДИНАЯ команда отчёта круга и открытия full для ВСЕХ ступеней (прежних и Т13), пять форм:

  python3 -m models_v2.gl3v.xgbtik.st7_otchet --suhoj --stupeni T13_a                 (только dev; ничего не открывает)
  python3 -m models_v2.gl3v.xgbtik.st7_otchet --check --krug N
  python3 -m models_v2.gl3v.xgbtik.st7_otchet --peresobrat --krug N
  python3 -m models_v2.gl3v.xgbtik.st7_otchet --otkryt --stupeni A,B --krug N --da "<решение владельца с датой>"   (ТОЛЬКО по команде)

Регистрирует имена ступеней листов 2–7 и вызывает `st6_otchet.main` (проверка полноты остатков Т2в — по файлам `ostatki/<ступень>/`, которые пишет каждая ячейка Т13).
"""
from __future__ import annotations

import sys

from . import st6_otchet, st7_stages


def main(argv=None) -> int:
    st7_stages.register()
    return st6_otchet.main(argv)


if __name__ == "__main__":
    sys.exit(main())
