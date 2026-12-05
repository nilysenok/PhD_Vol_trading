"""ЕДИНАЯ команда отчёта круга и открытия full для ВСЕХ ступеней (st2–st8, круги 3–6), одиннадцать форм (к десяти добавлена T2c45; обёртка над `otchet_run`):

  python3 -m models_v2.gl3v.xgbtik.st14_otchet --suhoj --stupeni T12_18g                 (только dev; ничего не открывает)
  python3 -m models_v2.gl3v.xgbtik.st14_otchet --check --krug N
  python3 -m models_v2.gl3v.xgbtik.st14_otchet --peresobrat --krug N
  python3 -m models_v2.gl3v.xgbtik.st14_otchet --svodka [--check]
  python3 -m models_v2.gl3v.xgbtik.st14_otchet --otkryt --stupeni A,B [--formy T2c45,T2p,…] --krug N --da "<решение владельца с датой>"   (ТОЛЬКО по команде)

Как `st11_otchet`, но ступени круга 6 и одиннадцать форм; `--formy` принимает любые из одиннадцати. Регистрация: ступени сверки st13 (`st13_stages.register`; без них пары
T12_17o_d / T12_17o_d5 из POPYTKI.csv роняли отчёт `KeyError`, баг 05.12.2026), ступени круга 6 (`st14_stages.register`), затем `st14_forms.enable()` —
последним (register сбрасывает список форм); сводка (`--svodka`) в этом процессе регистрирует то же (`otchet_svodka.register_all` подменён), иначе она потеряла бы пары T2c45 из
POPYTKI.csv. Справки T18g_0, T18gp_0 — в `otchet_odnost.SPRAVKA` (в выбор картин не входят).
"""
from __future__ import annotations

import sys

from . import otchet_odnost, otchet_popytki as P, otchet_run, otchet_svodka, st6_otchet, st9_otchet, st13_otchet, st13_stages, st14_forms, st14_stages


def st14_register_all() -> None:
    """Имена ступеней сверки st13 (T12_17o_d, T12_17o_d5 — в POPYTKI.csv с круга 5), затем круга 6 (внутри — прежние), затем одиннадцать форм."""
    st13_stages.register()
    st14_stages.register()
    st14_forms.enable()


def take_formy(argv: list) -> tuple:
    """(argv без `--formy X`, кортеж форм в порядке FORMS11 или None). Пустой список, неизвестная форма, `--formy` без `--otkryt` — BadArgs."""
    if "--formy" not in argv:
        return argv, None
    i = argv.index("--formy")
    if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
        raise st9_otchet.BadArgs("--formy без списка форм")
    names = [f for f in argv[i + 1].split(",") if f]
    bad = [f for f in names if f not in st14_forms.FORMS11]
    if not names or bad:
        raise st9_otchet.BadArgs(f"неизвестные формы {bad or names}; допустимы {list(st14_forms.FORMS11)}")
    if "--otkryt" not in argv:
        raise st9_otchet.BadArgs("--formy допустимо только с --otkryt")
    return argv[:i] + argv[i + 2:], tuple(f for f in st14_forms.FORMS11 if f in names)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        argv, formy = take_formy(argv)
    except st9_otchet.BadArgs as e:
        print(f"ОТКАЗ: {e}")
        return 2
    otchet_svodka.register_all = st14_register_all
    otchet_odnost.note = st13_otchet._note  # пометка «сверка…» у ступеней st13 — как в сводке, собранной st13_otchet (иначе --svodka --check разойдётся)
    st14_register_all()
    bad = st6_otchet.precheck(st9_otchet.precheck_argv(argv, formy))
    if bad:
        print(f"ОТКАЗ: {bad}")
        return 2
    if formy is not None:
        P.FORMS = formy  # P.register открывает только эти формы; отчёт (M.FORMS) читает формы пар из POPYTKI.csv
    return otchet_run.main(argv)


if __name__ == "__main__":
    sys.exit(main())
