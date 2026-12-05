"""ЕДИНАЯ команда отчёта круга и открытия full для ВСЕХ ступеней (st2–st8, круги 3–5 и сверка X-017), десять форм (обёртка над `st11_otchet`, как `st12_otchet`):

  python3 -m models_v2.gl3v.xgbtik.st13_otchet --suhoj --stupeni T12_17o_d                 (только dev; ничего не открывает)
  python3 -m models_v2.gl3v.xgbtik.st13_otchet --otkryt --stupeni T12_17o_d,T12_17o_d5 --formy exp,T2p --krug 5 --da "<решение владельца с датой>"   (ТОЛЬКО по команде)
  python3 -m models_v2.gl3v.xgbtik.st13_otchet --check --krug 5 | --peresobrat --krug 5 | --svodka [--check]

Регистратор `st11_register_all` подменён на `st13_register_all`: имена ступеней сверки (внутри — круг 5 и прежние), затем десять форм. Ступени T12_17o_d и T12_17o_d5 — справочные
(`otchet_odnost.SPRAVKA`): в таблицах есть, в выбор картин А и Б не входят; пометка строки в этом процессе — «сверка: без задетых пар IRAO в обучении» (`otchet_odnost.note` заменена здесь,
файл `otchet_odnost.py` меняется только строкой SPRAVKA).
"""
from __future__ import annotations

import sys

from . import otchet_odnost, st11_forms, st11_otchet, st13_stages

NOTE = "сверка: без задетых пар IRAO в обучении"
_NOTE0 = otchet_odnost.note


def _note(stage: str) -> str:
    return NOTE if stage in st13_stages.ST13 else _NOTE0(stage)


def st13_register_all() -> None:
    st13_stages.register()
    st11_forms.enable()


def main(argv=None) -> int:
    st11_otchet.st11_register_all = st13_register_all
    otchet_odnost.note = _note
    return st11_otchet.main(argv)


if __name__ == "__main__":
    sys.exit(main())
