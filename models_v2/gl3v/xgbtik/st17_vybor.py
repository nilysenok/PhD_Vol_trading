"""Выбор общей точки по якорям для журнала листа Л3: какие (точка Т5, gamma, число деревьев) выбрал `T12_20g` и какая точка Т5 / число деревьев — `T12_20m`.

  python3 -m models_v2.gl3v.xgbtik.st17_vybor [--yakorya 2017,2018,2019,2020,2021]   (по умолчанию — якоря до 2021 включительно)

Печатает по ячейке одной бумаги (выбор общий для всех бумаг якоря) строку «ступень h якорь: точка Т5, gamma, n, средний QLIKE валидации по прошлым якорям». Метрик full и 2019 нет.
"""
from __future__ import annotations

import argparse
import json

from . import grid, store
from .consts import ANCHORS
from .st2_stages import SETKA_T5
from .st17_stages import ST17, combos, is_g


def chosen(stage: str, h: int, year: int, t5: list) -> tuple:
    """(точка Т5, gamma, n, средний QLIKE) общего выбора ступени для (h, якорь); берётся ячейка первой бумаги из файлов ступени."""
    from models_v2.gl3v.common import data
    m = json.loads(store.paths(stage, data.TICKERS[0], h, year)[1].read_text())
    pt = combos(t5)[m["point"]][1] if is_g(stage) else m["point"]
    return pt, m["params"].get("gamma", 0.0), m["n_estimators"], m["qlike_val_mean_years"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yakorya", default=",".join(str(y) for y in ANCHORS if y <= 2021))  # якоря ≥ 2022 — валидационные годы 2021+; в журнал и отчёт не выводятся
    a = ap.parse_args(argv)
    t5 = grid.read_setka(SETKA_T5)
    for stage in ("T12_20g", "T12_20m"):
        for h in ST17[stage]["hs"]:
            for y in map(int, a.yakorya.split(",")):
                pt, g, n, q = chosen(stage, h, y, t5)
                print(f"{stage} h{h} якорь {y}: точка Т5 {pt}, gamma {g:g}, деревьев {n}, QLIKE валидации (среднее по якорям 2017…{y}) {q:.4f}")


if __name__ == "__main__":
    main()
