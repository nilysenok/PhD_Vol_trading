"""ЕДИНАЯ команда отчёта круга и открытия full для ВСЕХ ступеней (прежних и листов 2–6), пять форм exp / T2a / T2b / T2p / T2v:

  python3 -m models_v2.gl3v.xgbtik.st6_otchet --suhoj --stupeni T12_a                 (только dev; ничего не открывает)
  python3 -m models_v2.gl3v.xgbtik.st6_otchet --check --krug N
  python3 -m models_v2.gl3v.xgbtik.st6_otchet --peresobrat --krug N                   (пары только из POPYTKI.csv; новых попыток нет; «повторный просмотр»)
  python3 -m models_v2.gl3v.xgbtik.st6_otchet --otkryt --stupeni A,B --krug N --da "<решение владельца с датой>"   (ТОЛЬКО по команде)

Регистрирует имена ступеней листов 2–6 и пять форм (st6_forms) и вызывает `otchet_run.main`. Пара (ступень, T2v) при первом открытии — новая попытка
в POPYTKI.csv; прежние строки не меняются. Перед `--otkryt` проверяется полнота остатков Т2в всех названных ступеней: иначе отказ ДО записи попыток.
"""
from __future__ import annotations

import sys

from . import otchet_popytki, otchet_run, st6_ostatki, st6_stages


def precheck(argv: list, ctx=None) -> str | None:
    """Текст отказа ДО записи попыток: остатки Т2в неполны у названной при `--otkryt` ступени (ей запишется пара T2v) или у ступени,
    чья пара (ступень, T2v) уже в POPYTKI.csv (круг ≤ N; для `--otkryt`, `--check`, `--peresobrat`). У ступени без пары T2v остатки не нужны."""
    ctx = ctx or otchet_popytki.Ctx()
    need_v = []
    if "--otkryt" in argv and "--stupeni" in argv:
        need_v += [s for s in argv[argv.index("--stupeni") + 1].split(",") if s]
    if "--krug" in argv and any(k in argv for k in ("--otkryt", "--check", "--peresobrat")):
        krug = int(argv[argv.index("--krug") + 1])
        need_v += [r["stupen"] for r in otchet_popytki.read_table(ctx.popytki) if r["forma"] == "T2v" and int(r["krug"]) <= krug]
    for s in dict.fromkeys(need_v):
        ok, need = st6_ostatki.ready(s, ctx.cells)
        if ok != need:
            return f"остатки Т2в ступени {s}: готово {ok} из {need}; full не открыт, попытки не записаны"
    return None


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    st6_stages.register()
    bad = precheck(argv)
    if bad:
        print(f"ОТКАЗ: {bad}")
        return 2
    return otchet_run.main(argv)


if __name__ == "__main__":
    sys.exit(main())
