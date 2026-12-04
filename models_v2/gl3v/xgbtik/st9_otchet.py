"""ЕДИНАЯ команда отчёта круга и открытия full для ВСЕХ ступеней st2–st8, восемь форм (к пяти добавлены T2c30, T2c35, T2c40):

  python3 -m models_v2.gl3v.xgbtik.st9_otchet --suhoj --stupeni T12_13_a                 (только dev; ничего не открывает)
  python3 -m models_v2.gl3v.xgbtik.st9_otchet --check --krug N
  python3 -m models_v2.gl3v.xgbtik.st9_otchet --peresobrat --krug N
  python3 -m models_v2.gl3v.xgbtik.st9_otchet --svodka [--check]                          (правило X-012; восемь форм, круги 1 и 2)
  python3 -m models_v2.gl3v.xgbtik.st9_otchet --otkryt --stupeni A,B --formy T2c30,T2c35,T2c40 --krug N --da "<решение владельца с датой>"   (ТОЛЬКО по команде)

`--formy` (только с `--otkryt`): открываются пары (названная ступень × названная форма); остальные пары не трогаются и повторными просмотрами не пишутся.
Без `--formy` — все восемь форм названных ступеней (как у st8_otchet для пяти). Остатки Т2в у названных ступеней требуются, только если среди `--formy` есть T2v.
Регистрация: st8 (ступени, пять форм), затем st9_forms.enable() — последним, иначе st6_forms сбросит список до пяти; вызов `otchet_run.main` напрямую
(а не st8_otchet → st7_otchet → st6_otchet.main, которые регистрируют заново и сбросили бы список).
"""
from __future__ import annotations

import sys

from . import otchet_popytki as P, otchet_run, st6_otchet, st8_stages, st9_forms


class BadArgs(Exception):
    pass


def take_formy(argv: list) -> tuple:
    """(argv без `--formy X`, кортеж форм в порядке FORMS8 или None). Пустой список, неизвестная форма, `--formy` без `--otkryt` — BadArgs."""
    if "--formy" not in argv:
        return argv, None
    i = argv.index("--formy")
    if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
        raise BadArgs("--formy без списка форм")
    names = [f for f in argv[i + 1].split(",") if f]
    bad = [f for f in names if f not in st9_forms.FORMS8]
    if not names or bad:
        raise BadArgs(f"неизвестные формы {bad or names}; допустимы {list(st9_forms.FORMS8)}")
    if "--otkryt" not in argv:
        raise BadArgs("--formy допустимо только с --otkryt")
    return argv[:i] + argv[i + 2:], tuple(f for f in st9_forms.FORMS8 if f in names)


def precheck_argv(argv: list, formy) -> list:
    """Остатки Т2в у названных ступеней нужны, только если пара (ступень, T2v) будет записана; существующие пары T2v проверяются всегда."""
    if formy is not None and "T2v" not in formy and "--stupeni" in argv:
        i = argv.index("--stupeni")
        return argv[:i] + argv[i + 2:]
    return argv


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        argv, formy = take_formy(argv)
    except BadArgs as e:
        print(f"ОТКАЗ: {e}")
        return 2
    st8_stages.register()
    st9_forms.enable()
    bad = st6_otchet.precheck(precheck_argv(argv, formy))
    if bad:
        print(f"ОТКАЗ: {bad}")
        return 2
    if formy is not None:
        P.FORMS = formy  # P.register открывает только эти формы; отчёт (M.FORMS) читает формы пар из POPYTKI.csv
    return otchet_run.main(argv)


if __name__ == "__main__":
    sys.exit(main())
