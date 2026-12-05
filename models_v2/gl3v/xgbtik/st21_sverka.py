"""Счётчики сверки IRAO новой версии (X-021 п. 2): только json ячеек (`cells/`), прогнозы не читаются, чисел full и 2019 нет.

  python3 -m models_v2.gl3v.xgbtik.st21_sverka

Печатает: сколько пар исключено по горизонтам; сколько ячеек каждой ступени пересчитано (нет пометки copied_from) и сколько скопировано; в скольких парах (h, якорь) из 27 общая точка
(точка сетки, n_estimators) T12_18gp12_d отличается от T12_18gp12; сколько у IRAO ячеек настройки с иными кривыми валидации, чем у базы. Отчёт со сравнением метрик — не здесь (числа full открывает дирижёр).
"""
from __future__ import annotations

import json
from pathlib import Path

from models_v2.gl3v.common import data

from . import st21_stages as S, store
from .consts import ANCHORS, CELLS, HORIZONS
from .st13_excl import pairs_of


def meta(stage: str, t: str, h: int, y: int, root: Path = CELLS) -> dict:
    return json.loads(store.paths(stage, t, h, y, root)[1].read_text())


def counters(root: Path = CELLS) -> dict:
    """{'pairs': {h: число пар}, 'calc': {ступень: пересчитано}, 'copy': {ступень: скопировано}, 'new_point': [(h, якорь, (точка, n) базы, (точка, n) новой)], 'curves_changed': число}."""
    pairs = pairs_of(S.ST21["T12_18gp12_d"]["excl"])
    out = {"pairs": {h: sum(1 for p in pairs if p[2] == h) for h in HORIZONS}, "calc": {}, "copy": {}, "new_point": []}
    for st in S.ORDER:
        flags = [("copied_from" in meta(st, t, h, y, root)) for t in data.TICKERS for h in HORIZONS for y in ANCHORS]
        out["calc"][st], out["copy"][st] = flags.count(False), flags.count(True)
    base, new = S.ST21["T12_18gp12_d"]["base"], "T12_18gp12_d"
    for h in HORIZONS:
        for y in ANCHORS:
            b, n = meta(base, "IRAO", h, y, root), meta(new, "IRAO", h, y, root)
            if (b["point"], b["n_estimators"]) != (n["point"], n["n_estimators"]):
                out["new_point"].append((h, y, (b["point"], b["n_estimators"]), (n["point"], n["n_estimators"])))
    tune, tb = "T18gp12_5d", S.ST21["T18gp12_5d"]["base"]
    out["curves_changed"] = sum(meta(tune, "IRAO", h, y, root)["qlike_val"] != meta(tb, "IRAO", h, y, root)["qlike_val"] for h in HORIZONS for y in ANCHORS)
    return out


def main() -> None:
    c = counters()
    print("пар исключено (бумага IRAO), по горизонтам: " + ", ".join(f"h{h}: {n}" for h, n in c["pairs"].items()))
    for st in S.ORDER:
        print(f"{st}: пересчитано {c['calc'][st]}, скопировано {c['copy'][st]} (всего {c['calc'][st] + c['copy'][st]})")
    print(f"пар (h, якорь) из {len(HORIZONS) * len(ANCHORS)} со сменой общей точки или n: {len(c['new_point'])}")
    for h, y, b, n in c["new_point"]:
        print(f"  h{h} якорь {y}: (точка, n) было {b}, стало {n}")
    print(f"ячеек настройки IRAO с иными кривыми валидации, чем у базы: {c['curves_changed']} из {len(HORIZONS) * len(ANCHORS)}")


if __name__ == "__main__":
    main()
