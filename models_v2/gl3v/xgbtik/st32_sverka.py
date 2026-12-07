"""Сверки К10-Л2 на боевых данных (только даты прогноза 2017–2021, цель ≤ 31.12.2021 — окно dev; ничего позже 2021 не читается и не печатается).

  python3 -m models_v2.gl3v.xgbtik.st32_sverka --nol ИМЯ[,ИМЯ…]          T27o_0: ŷ = ряд опоры побитно (строки, максимум расхождения)
  python3 -m models_v2.gl3v.xgbtik.st32_sverka --obuchenie ИМЯ           ячеек без обучающих строк настройки (`no_train`) по ступеням с деревьями своей бумаги (все якоря: счётчик, не метрика)
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from models_v2.gl3v.common import data

from . import ocenka, st32_opora as OP, st32_stages as S, store
from .consts import ANCHORS, CELLS, HORIZONS


def nol(o: str, root=CELLS, oroot=None) -> list:
    """[(h, строк, максимум |ŷ − опора|)] по строкам dev ступени T27o_0; ячейки не готовы — ValueError."""
    out = []
    for h in HORIZONS:
        rows = ocenka.read_stage(f"T27{o}_0", h, ocenka.DEV["years"], ocenka.DEV["tmax"], root)
        if rows is None:
            raise ValueError(f"T27{o}_0 h{h}: ячейки не готовы")
        m = rows.merge(OP.load_opora(o, h, oroot)[["ticker", "date", "opora"]], on=["ticker", "date"], how="left")
        if m["opora"].isna().any() or len(m) != len(rows):
            raise ValueError("строки ячеек без пары в ряду опоры")
        out.append((h, len(m), float(np.abs(m["yhat"].to_numpy(dtype=float) - m["opora"].to_numpy(dtype=float)).max())))
    return out


def no_train(stages: list, root=CELLS) -> dict:
    """{ступень: {h: число готовых ячеек с no_train}} (по json ячеек, без чтения прогнозов)."""
    out = {}
    for st in stages:
        out[st] = {}
        for h in S.ST32[st]["hs"]:
            n = 0
            for y in ANCHORS:
                for t in data.TICKERS:
                    js = store.paths(st, t, h, y, root)[1]
                    n += bool(js.exists() and json.loads(js.read_text()).get("no_train"))
            out[st][h] = n
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nol")
    ap.add_argument("--obuchenie")
    a = ap.parse_args(argv)
    S.register()
    for o in (a.nol.split(",") if a.nol else []):
        for h, n, d in nol(o):
            print(f"T27{o}_0 h{h}: строк {n}, максимум |ŷ − опора| {d:g}")
    if a.obuchenie:
        for st, v in no_train([s for s in S.stages_of_opora(a.obuchenie) if S.ST32[s]["kind"] in ("tune", "multi", "u")]).items():
            print(st, v)


if __name__ == "__main__":
    main()
