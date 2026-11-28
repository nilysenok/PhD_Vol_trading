"""Р4-T4C4b: ряды full цикла 4 для отчёта `C4_FULL.md` (шкала О, дата ≤ 2025-12-31, t⁺ ≤ 2026-02-27 — ключи FIX, толкование (60)).

Full — только F и принятые ступени (Ж-314 п. 9): ничего не подбирается, цепочка берётся из dev-единицы цикла 4 (`T4C4H<h>.unit_h<h>_O.pkl`).
- h1: цепочка = база слота (D1 над B0 = L, принята в C2) без новых ступеней — ряд F готов: `T4C4K.full_h1.pkl` (4 пары `T4C4K.*.full` зарегистрированы листом Р4-T4C4a);
  здесь он только читается; сверка F с пересчётом цепочки на кадре full — побитно (`check_h1`, один проход, без перестановок и новых пар).
- h5, h22: ступени не приняты на dev → F ≡ B0 = канал B0 (резерв по (47)); новых пар full нет, расчёт — чтение рядов каналов манифеста.
Принятая новая ступень потребовала бы `reg full <h> --write` и счёта full с контролями: ветка здесь не реализована и отказывает (на dev цикла 4 ничего не принято).
"""
from __future__ import annotations

import pickle

import numpy as np

from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c3 import frame as FR3
from models_v2.gl3v.t4c4 import frame as FR4, h1k, run

SERIES_H1 = ("H", "X", "L", "B0", "F", "D1r", "C1k")


def dev_unit(h: int) -> dict:
    with open(run.unit_path(h), "rb") as f:
        return pickle.load(f)


def check_chain(h: int, u: dict) -> None:
    """Допустимы только база слота (h1: ['D1']) и пустая цепочка; иное — отказ (новая принятая ступень требует регистрации full)."""
    if u["chain"] != ([] if h != 1 else ["D1"]):
        raise C2.NotFrozen(f"h{h}: на dev принята цепочка {u['chain']}: счёт full принятых ступеней — через `reg full {h} --write` (не реализовано: на dev цикла 4 ничего не принято)")


def check_h1(r: dict) -> float:
    """Пересчёт F цепочки D1 над L на кадре full (одним проходом) побитно равен ряду `T4C4K`; -> максимум |разности| (ожидается 0.0)."""
    fr, steps, comp, hist = h1k.prepare("full")
    f = h1k.H1.series_of(fr, steps, comp, "L", hist)["F"]
    return float(np.abs(np.asarray(f) - np.asarray(r["series"]["F"])).max())


def h1_series() -> tuple:
    with open(h1k.PKL, "rb") as f:
        r = pickle.load(f)
    if len(r["key"]) != h1k.N_KEYS or r["chain"] != ["D1"] or r["b0"] != "L":
        raise C2.NotFrozen("T4C4K.full_h1.pkl: ожидается 39488 ключей, цепочка ['D1'] над L")
    return r["key"][["date", "ticker", "y", "tp"]].copy(), {k: np.asarray(r["series"][k]) for k in SERIES_H1}, r


def channel_series(h: int, u: dict) -> tuple:
    """h5, h22: кадр full и ln каналов; F ≡ B0 (ничего не принято). -> (key, ser, None)."""
    fr = FR4.base_frame(h, "full")
    comp = FR3.channels(fr)["geo"]
    ser = {"H": comp["H"], "X": comp["X"], "L": comp["L"], "B0": comp[u["b0"]]}
    return fr[["date", "ticker", "y", "tp"]].copy(), {**ser, "F": ser["B0"]}, None


def full_series(h: int, u: dict) -> tuple:
    """-> (key, {H, X, L, B0, F[, D1r, C1k]} ln, исходная единица h1 или None)."""
    check_chain(h, u)
    return h1_series() if h == 1 else channel_series(h, u)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["check_h1"]:
        print("h1: max |ln F(пересчёт цепочки на кадре full) - ln F(T4C4K)| =", check_h1(h1_series()[2]))
    else:
        raise SystemExit("python3 -W ignore -m models_v2.gl3v.t4c4.fullser check_h1")
