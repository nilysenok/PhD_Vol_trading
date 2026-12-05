"""ЕДИНАЯ команда отчёта круга и открытия full для ВСЕХ ступеней (st2–st8, круги 3–5), десять форм (обёртка над `st11_otchet`):

  python3 -m models_v2.gl3v.xgbtik.st12_otchet --suhoj --stupeni T12_17l                 (только dev; ничего не открывает)
  python3 -m models_v2.gl3v.xgbtik.st12_otchet --check --krug N
  python3 -m models_v2.gl3v.xgbtik.st12_otchet --peresobrat --krug N
  python3 -m models_v2.gl3v.xgbtik.st12_otchet --svodka [--check]
  python3 -m models_v2.gl3v.xgbtik.st12_otchet --otkryt --stupeni A,B [--formy T2c15,T2c20,…] --krug N --da "<решение владельца с датой>"   (ТОЛЬКО по команде)

`st11_otchet.main` берёт регистратор из своего глобального имени `st11_register_all` (для себя и для `--svodka`); здесь оно заменено на `st12_register_all`: имена
ступеней круга 5 (внутри — прежние), затем десять форм — последними (register сбрасывает список форм). Справки T17l_0, T17p_0, T17o_0 — в `otchet_odnost.SPRAVKA`
(в выбор картин не входят).
"""
from __future__ import annotations

import sys

from . import st11_forms, st11_otchet, st12_stages


def st12_register_all() -> None:
    st12_stages.register()
    st11_forms.enable()


def main(argv=None) -> int:
    st11_otchet.st11_register_all = st12_register_all
    return st11_otchet.main(argv)


if __name__ == "__main__":
    sys.exit(main())
