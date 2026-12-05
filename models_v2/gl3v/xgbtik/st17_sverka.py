"""Гейт Т20г: кривые gamma = 0 (точки 32, 9, 24, 3), обученные заново кодом листа (`st17_cell`), совпадают с готовыми кривыми T18gp12_5 (то, что переиспользует ячейка T20g_5).

  python3 -m models_v2.gl3v.xgbtik.st17_sverka [--tikery SBER,LKOH] [--yakorya 2017,2020,2023] [--h 5,22]

Пересчёт с нуля (без переиспользования): допуск 1e-9 по QLIKE валидации в каждой точке кривой. Печатает «РАСХОЖДЕНИЙ N» (N — число несовпавших точек кривой). Только валидационные
QLIKE (годы Y−1 якорей), метрик full и 2019 нет.
"""
from __future__ import annotations

import argparse

import pandas as pd

from models_v2.gl3v.common import data

from . import grid
from .consts import CELLS, MATRIX, NS
from .st2_stages import SETKA_T5
from .st14_cell import _setup
from .st17_cell import BASE_STAGE, curve_of, load_curve0
from .st17_stages import GAMMAS, POINTS, combos


def compare(panel, ticker: str, h: int, year: int, all_cols: list, t5: list, root=CELLS, ns: tuple = NS) -> list:
    """[(точка Т5, n, готовая, пересчитанная)] по несовпавшим (> 1e-9) точкам кривой gamma = 0; пусто — совпало."""
    c = _setup(panel, BASE_STAGE, ticker, h, year, all_cols, root)
    cmb = [x for x in combos(t5) if x[0]["gamma"] == GAMMAS[0]]
    curve, _ = curve_of(c, cmb, ns, 1, None, None, False)
    ready = load_curve0(ticker, h, year, root)
    return [(cmb[i][1], n, ready[(cmb[i][1], n)], q) for i, n, q in curve if not abs(ready[(cmb[i][1], n)] - q) <= 1e-9]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tikery", default="SBER,LKOH,AFLT,VTBR")
    ap.add_argument("--yakorya", default="2017,2020,2023")
    ap.add_argument("--h", default="5,22")
    a = ap.parse_args(argv)
    panel, cols, t5 = pd.read_parquet(MATRIX), data.feature_cols(), grid.read_setka(SETKA_T5)
    bad = n = 0
    for t in a.tikery.split(","):
        for h in map(int, a.h.split(",")):
            for y in map(int, a.yakorya.split(",")):
                diff = compare(panel, t, h, y, cols, t5)
                n += 1
                bad += len(diff)
                print(f"{t} h{h} Y{y}: точки {list(POINTS)}, не совпало {len(diff)}" + (f" {diff[:3]}" if diff else ""), flush=True)
    print(f"ПРОВЕРЕНО ЯЧЕЕК {n}; РАСХОЖДЕНИЙ {bad}")


if __name__ == "__main__":
    main()
