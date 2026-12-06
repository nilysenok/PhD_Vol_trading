"""HARJ-CENTR: командная строка. `python3 -m models_v2.gl3v.harj_centr`:
  --krug N --kletki     развернуть K<N>/SETKA.json в K<N>/KLETKI.csv (без счёта)
  --krug N --reg        регистрация пар ДО счёта (карточка закоммичена; код не менялся после записи code_sha)
  --krug N --all        контроль K11.Jl15 → dev → full и тест 2019 (через реестр и счётчик) → выходы круга; повтор не увеличивает счётчик
  --krug N --teksty     пересобрать VYBOR.md, REZULTAT.md, GATES.md посчитанного круга из его STUPENI.csv на диске: без пересчёта, реестра, счётчиков и рядов; STUPENI.csv не тронут
  --krug N --check      пересборка и сверка выходов, реестра, счётчиков, code_sha (ничего не пишет; код 1 при расхождении)
  --krug N --perekod    перерегистрация кода после правки счётного модуля: пересчёт всех клеток круга новым кодом, побитная сверка рядов и чисел; запись в реестр только при полном совпадении (счётчики не растут)
  --sosedi ID           таблица соседей клетки по посчитанным клеткам кругов ≥ 12 и базовой
  --sosedi ID --out ПРЕФИКС  то же в `ПРЕФИКС.md` (таблицы ≤ 60 знаков, имена номерами) и `ПРЕФИКС.csv`
  --ryady ID --out КАТАЛОГ  ряды посчитанной клетки для пакетов по версии: копии full и теста 2019 (sha сверена с STUPENI.csv) и прогнозы 2026 (`k6_ryady`)
  --period-b ID [ID…]   период 2017 — 03.02.2026 для названных посчитанных клеток
  --period-md           CENTR/PERIOD_B.md: период до 03.02.2026 для базовой, кандидата и второй клетки рядом (читает csv и ряды, ничего не считает заново в реестре)
  --itog                CENTR/ITOG_CENTR.md: сводка центрирования (круги 12–16, счётчики, три версии рядом)
Режима «посчитать и показать без записи в реестр» нет. Неизвестный флаг — отказ без записи. Потоки задаёт вызывающий (OMP_NUM_THREADS=2)."""
from __future__ import annotations

import sys

USAGE = "использование: python3 -m models_v2.gl3v.harj_centr (--krug N (--kletki | --reg | --all | --check | --perekod | --teksty) | --sosedi ID [--out ПРЕФИКС] | --ryady ID --out КАТАЛОГ | --period-b ID [ID…] | --period-md | --itog)"


def run(argv: list) -> int:
    from . import ct_krug as K, ct_period as PB, ct_reg as R, ct_setka as ST, ct_sosedi as N, ct_spec as S, ct_sverka as SV  # noqa: PLC0415

    if len(argv) == 2 and argv[0] == "--sosedi":
        print(N.cmd_sosedi(argv[1]), end="")
        return 0
    if len(argv) == 4 and argv[0] == "--sosedi":
        from . import k6_sosedi_md as SM  # noqa: PLC0415

        print("\n".join(SM.cmd_out(argv[1], argv[3])))
        return 0
    if len(argv) == 4 and argv[0] == "--ryady":
        from pathlib import Path  # noqa: PLC0415

        from . import k6_ryady as RY  # noqa: PLC0415

        print("\n".join(RY.collect(argv[1], Path(argv[3]))))
        return 0
    if argv == ["--period-md"]:
        from . import k7_period_md as PMD  # noqa: PLC0415

        print("\n".join(PMD.cmd_period_md()))
        return 0
    if argv == ["--itog"]:
        from . import k7_itog as IT  # noqa: PLC0415

        print("\n".join(IT.cmd_itog()))
        return 0
    if len(argv) >= 2 and argv[0] == "--period-b":
        print("\n".join(PB.cmd_period_b(argv[1:])))
        return 0
    n, cmd = int(argv[1]), argv[2]
    if cmd == "--kletki":
        print("\n".join(ST.cmd_kletki(n)))
    elif cmd == "--reg":
        print("\n".join(R.cmd_reg(n)))
    elif cmd == "--all":
        print("\n".join(K.cmd_all(n, S.read_cells(n))), flush=True)
    elif cmd == "--perekod":
        print("\n".join(SV.perekod(n)))
    elif cmd == "--teksty":
        from . import ct_vyhody as VY  # noqa: PLC0415

        print("\n".join(VY.write_teksty(n)))
    else:
        bad = SV.check(n)
        print("\n".join(bad) if bad else f"HARJ CENTR K{n}: карточка, регистрация, код, контроль, числа, ряды, счётчики и тексты совпадают с пересборкой: ok")
        return 1 if bad else 0
    return 0


def main(argv: list) -> int:
    ok = argv in (["--period-md"], ["--itog"]) or (len(argv) == 3 and argv[0] == "--krug" and argv[1].isdigit() and argv[2] in ("--kletki", "--reg", "--all", "--check", "--perekod", "--teksty")) or (len(argv) == 2 and argv[0] == "--sosedi") or (len(argv) == 4 and argv[0] == "--sosedi" and argv[2] == "--out") or (len(argv) == 4 and argv[0] == "--ryady" and argv[2] == "--out") or (len(argv) >= 2 and argv[0] == "--period-b")
    if not ok:
        print(USAGE, file=sys.stderr)
        return 2
    try:
        return run(argv)
    except SystemExit as e:
        print(f"отказ: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
