"""ЕДИНАЯ команда отчёта круга и открытия full для ВСЕХ ступеней (st2–st8, круги 3 и 4), десять форм (к восьми добавлены T2c15, T2c20):

  python3 -m models_v2.gl3v.xgbtik.st11_otchet --suhoj --stupeni T12_16q                 (только dev; ничего не открывает)
  python3 -m models_v2.gl3v.xgbtik.st11_otchet --check --krug N
  python3 -m models_v2.gl3v.xgbtik.st11_otchet --peresobrat --krug N
  python3 -m models_v2.gl3v.xgbtik.st11_otchet --svodka [--check]
  python3 -m models_v2.gl3v.xgbtik.st11_otchet --otkryt --stupeni A,B [--formy T2c15,T2c20,…] --krug N --da "<решение владельца с датой>"   (ТОЛЬКО по команде)

Как `st9_otchet`, но ступени круга 4 и десять форм; `--formy` принимает любые из десяти. Регистрация: ступени (st11_stages.register), затем st11_forms.enable() — последним
(register сбрасывает список форм); сводка (`--svodka`) в этом процессе регистрирует то же самое (`otchet_svodka.register_all` подменён на `st11_register_all`), иначе она
вернула бы восемь форм и молча потеряла бы пары T2c15 / T2c20 из POPYTKI.csv. Справки T16q_0, T16s_0, T16r_0 — в `otchet_odnost.SPRAVKA` (в выбор картин не входят).
"""
from __future__ import annotations

import sys

from . import otchet_popytki as P, otchet_run, otchet_svodka, st6_otchet, st9_otchet, st11_forms, st11_stages


def st11_register_all() -> None:
    st11_stages.register()
    st11_forms.enable()


def take_formy(argv: list) -> tuple:
    """(argv без `--formy X`, кортеж форм в порядке FORMS10 или None). Пустой список, неизвестная форма, `--formy` без `--otkryt` — BadArgs."""
    if "--formy" not in argv:
        return argv, None
    i = argv.index("--formy")
    if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
        raise st9_otchet.BadArgs("--formy без списка форм")
    names = [f for f in argv[i + 1].split(",") if f]
    bad = [f for f in names if f not in st11_forms.FORMS10]
    if not names or bad:
        raise st9_otchet.BadArgs(f"неизвестные формы {bad or names}; допустимы {list(st11_forms.FORMS10)}")
    if "--otkryt" not in argv:
        raise st9_otchet.BadArgs("--formy допустимо только с --otkryt")
    return argv[:i] + argv[i + 2:], tuple(f for f in st11_forms.FORMS10 if f in names)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        argv, formy = take_formy(argv)
    except st9_otchet.BadArgs as e:
        print(f"ОТКАЗ: {e}")
        return 2
    otchet_svodka.register_all = st11_register_all
    st11_register_all()
    bad = st6_otchet.precheck(st9_otchet.precheck_argv(argv, formy))
    if bad:
        print(f"ОТКАЗ: {bad}")
        return 2
    if formy is not None:
        P.FORMS = formy  # P.register открывает только эти формы; отчёт (M.FORMS) читает формы пар из POPYTKI.csv
    return otchet_run.main(argv)


if __name__ == "__main__":
    sys.exit(main())
