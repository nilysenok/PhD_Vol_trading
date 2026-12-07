"""Сверки К9-Л2 на боевых данных (только даты прогноза 2017–2021, цель ≤ 31.12.2021 — окно dev; ничего позже 2021 не читается и не печатается).

  python3 -m models_v2.gl3v.xgbtik.st29_sverka --nol [--opora k]   T26s_0: ŷ = ряд опоры побитно (строки, максимум расхождения)
  python3 -m models_v2.gl3v.xgbtik.st29_sverka --obuchenie [--opora k]   сколько ячеек без обучающих строк настройки (`no_train`) по ступеням с деревьями своей бумаги (все якоря: счётчик, не метрика)
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from . import ocenka, st29_opora as OP, st29_stages as S, store
from .consts import ANCHORS, CELLS, HORIZONS
from models_v2.gl3v.common import data


def nol(s: str, root=CELLS) -> list:
    """[(h, строк, максимум |ŷ − опора|)] по строкам dev ступени T26s_0; ячейки не готовы — ValueError."""
    out = []
    for h in HORIZONS:
        rows = ocenka.read_stage(f"T26{s}_0", h, ocenka.DEV["years"], ocenka.DEV["tmax"], root)
        if rows is None:
            raise ValueError(f"T26{s}_0 h{h}: ячейки не готовы")
        op = OP.load_opora(s, h)[["ticker", "date", "opora"]]
        m = rows.merge(op, on=["ticker", "date"], how="left")
        if m["opora"].isna().any() or len(m) != len(rows):
            raise ValueError("строки ячеек без пары в ряду опоры")
        out.append((h, len(m), float(np.abs(m["yhat"].to_numpy(dtype=float) - m["opora"].to_numpy(dtype=float)).max())))
    return out


def no_train(stages: list, root=CELLS) -> dict:
    """{ступень: {h: число готовых ячеек с no_train}} (по json ячеек, без чтения прогнозов)."""
    out = {}
    for st in stages:
        out[st] = {}
        for h in S.ST29[st]["hs"]:
            n = 0
            for y in ANCHORS:
                for t in data.TICKERS:
                    js = store.paths(st, t, h, y, root)[1]
                    n += bool(js.exists() and json.loads(js.read_text()).get("no_train"))
            out[st][h] = n
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nol", action="store_true")
    ap.add_argument("--obuchenie", action="store_true")
    ap.add_argument("--opora", default="k")
    a = ap.parse_args(argv)
    S.register()
    if a.nol:
        for h, n, d in nol(a.opora):
            print(f"T26{a.opora}_0 h{h}: строк {n}, максимум |ŷ − опора| {d:g}")
    if a.obuchenie:
        for st, v in no_train([s for s in S.stages_of_opora(a.opora) if S.ST29[s]["kind"] in ("tune", "multi", "u")]).items():
            print(st, v)


if __name__ == "__main__":
    main()
