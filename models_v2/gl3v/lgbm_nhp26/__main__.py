"""python3 -m models_v2.gl3v.lgbm_nhp26 (--plan | --run --h N | --table | --check) [--data-root P] [--threads N≤3]

--plan        что будет прочитано и куда записано; данные 2026 года не читаются (только наличие файлов).
--warm --h 1 --seed S   обучает единицы зерна h1 в кэш (без замка; ряд не собирается); три зерна — три процесса.
--run --h N   горизонт 1 | 5 | 22 (h22 считает версии без сигнала и с сигналом): замок, одноразовая; сверка части 2017–2025 с рядом ворот ≤ 1e-12; ряд до 03.02.2026 и P26_REZULTAT.
--table       DVA_PERIODA.md / .csv из результатов запусков и рядов новой HAR-J.
--check       сверки: HAR-J = записке, М17 2017–2025 = воротам, даты рядов ≤ 2026-02-03, ширина таблицы ≤ 60; rc 1 при любой проблеме.
Неизвестный флаг — отказ (rc 2) до любых действий.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from models_v2.gl3v.lgbm_nhp26 import spec


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        print(f"ОТКАЗ: {message}; ничего не выполнено\n{__doc__}", file=sys.stderr)
        raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="lgbm_nhp26", allow_abbrev=False)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("--plan", "--run", "--warm", "--table", "--check"):
        g.add_argument(f, action="store_true")
    ap.add_argument("--h", type=int, default=None, choices=spec.HORIZONS)
    ap.add_argument("--seed", type=int, default=None, choices=(42, 43, 44))
    ap.add_argument("--data-root", default=str(spec.EXT))
    ap.add_argument("--threads", type=int, default=3, choices=(1, 2, 3))
    return ap


def plan(root: Path) -> None:
    print(f"предел дат: {spec.LIMIT.date()} (предикат чтения date < {spec.UNTIL.date()}); отложенная выборка с {spec.FWD_FROM.date()} не читается; данные 2026 не читаются в --plan")
    need = {1: ["moex_volatility/data/features/features_all.parquet", "data/regen/features_pit_v3.parquet", "data/iss_check/bars_10m_full/SBER.parquet"],
            5: ["data/regen/gl3v/UPR8/UPR8.LG5.GF175_dev_s42.parquet", "data/regen/gl3v/UPR8/UPR8.LG5.GF175_add_s42.parquet", "moex_volatility/data/features/features_all.parquet"],
            22: ["data/regen/gl3v/T3/T3c3.F3.full.h22.s0.parquet", "data/regen/gl3v/T4/T4K3.MON.full.h22.s42.parquet", "data/calendar/torgovye_dni_moex.csv", "docs/issledovaniya/div_sverka_svod.csv"]}
    for hz, vs in spec.RUNS.items():
        p = spec.paths(hz)
        print(f"h{hz}: версии {[spec.VERSIONS[v][0] for v in vs]}; ряд ворот {spec.VERSIONS[vs[0]][2]} ({(spec.REG / spec.VERSIONS[vs[0]][2]).is_file()})")
        print(f"   входы (корень {root}): " + "; ".join(f"{r} [{(root / r).exists()}]" for r in need[hz]))
        print(f"   опора: nh/opora/OPORA_h{hz}.parquet [{(spec.REG / f'nh/opora/OPORA_h{hz}.parquet').is_file()}]; замок {p['lock'].name} [{p['lock'].exists()}]; выход {p['series'].name}, {p['res_md'].name}")


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    root = Path(a.data_root)
    if a.plan:
        plan(root)
        return 0
    if a.table:
        from models_v2.gl3v.lgbm_nhp26 import table
        table.write()
        print("DVA_PERIODA.md / .csv записаны")
        return 0
    if a.check:
        from models_v2.gl3v.lgbm_nhp26 import table
        bad = table.check()
        print("check: " + ("ok" if not bad else "\n  ".join(["ПРОБЛЕМЫ:", *bad])))
        return 0 if not bad else 1
    if a.warm:
        if a.h != 1 or a.seed is None:
            print("ОТКАЗ: --warm только для --h 1 и с --seed 42|43|44", file=sys.stderr)
            return 2
        from models_v2.gl3v.lgbm_nhp26 import h1
        h1.warm(a.seed, root, a.threads, spec.OUT / "cache_h1")
        print(f"h1 зерно {a.seed}: единицы в кэше")
        return 0
    if a.h is None:
        print("ОТКАЗ: --run требует --h 1|5|22", file=sys.stderr)
        return 2
    from models_v2.gl3v.lgbm_nhp26 import core
    try:
        core.run(a.h, root, a.threads)
    except spec.Refusal as e:
        print(f"ОТКАЗ: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
