"""Р5-SIMPXGB: калибровка на собственном ряде (37, правило (24) `kal.evalu.choose`) и не меньшая эффективность (42, `stat.boot.ni_upper`).
Только сохранённые ряды; калибровка по закрытым парам (PIT, `kal.pit`); окно dev — строгое t⁺ ≤ 31.12.2021. Ряд `B` — база (T2U.Kv.r2 / T2U.Kv)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17
from models_v2.gl3v.kal import calc as kcalc, evalu, spec as kspec
from models_v2.gl3v.stat import boot, series as sser
from models_v2.gl3v.t2s2 import spec as S

_RAW: dict = {}
KEYS = ["date", "ticker", "rv", "f"]


def cell_of(k: str, h: int) -> kspec.Cell:
    """Ячейка калибровки: поправки в ряде нет, варианты КЛ1–КЛ4, КЛ6, КЛ6b (КЛ5 нет)."""
    return kspec.Cell("XGBS2", S.series_id(k, h), h, S.series_id(k, h), False, kspec.NO5, ())


def raw_frames(k: str, h: int) -> list:
    """Кадры (по зёрнам) ряда со столбцами date, ticker, rv, f, tp; строки позже 2025 не читаются."""
    if (k, h) not in _RAW:
        P = kcalc._tp_table()[["date", "ticker", f"y{h}", f"tp{h}"]]
        out = []
        for p in S.paths(k, h):
            m = sser.read_frame(p).merge(P, on=["date", "ticker"], how="left")
            if m[f"tp{h}"].isna().any():
                raise ValueError(f"{k} h{h}: t⁺ не найдено")
            out.append(m.rename(columns={f"tp{h}": "tp"})[KEYS + ["tp"]])
        _RAW[(k, h)] = out
    return _RAW[(k, h)]


def calibrated_tp(k: str, h: int, variant: str) -> list:
    c = cell_of(k, h)
    return [kcalc.calibrate(x, variant, c) for x in raw_frames(k, h)]


def final_frames(k: str, h: int, kl: str) -> list:
    """Кадры версии с её КЛ (KL0 — исходные), только date, ticker, rv, f."""
    src = raw_frames(k, h) if kl == "KL0" else calibrated_tp(k, h, kl)
    return [d[KEYS] for d in src]


def rows_dev(k: str, h: int) -> tuple:
    """(строки по вариантам на dev, выбранный вариант) — правило (24) на самом ряде k."""
    rows = [{"variant": v} | evalu.check(evalu.pair_L(raw_frames(k, h), calibrated_tp(k, h, v)), h, "dev") for v in S.VARIANTS]
    for r in rows:
        r["accepted"] = evalu.accepted(r)
    pick = evalu.choose({r["variant"]: r for r in rows})
    for r in rows:
        r["selected"] = r["variant"] == pick
    return rows, pick


def m17_pair(k: str, h: int, kl: str, w: str) -> dict:
    """М17 и D1 версии (с КЛ kl) в окне w против её КЛ0."""
    return evalu.check(evalu.pair_L(raw_frames(k, h), final_frames(k, h, kl)), h, w)


def ni(cand: list, base: list, h: int) -> dict:
    """(42): кандидат (простая, a) против базы (точная, b) на dev, B = 2000, seed 2811."""
    return boot.ni_upper(cand, base, h, "dev", boot.B_NI)


def steadiness(cand: list, base: list, h: int) -> dict:
    """Устойчивость (87, без порога): лет dev из 5 и бумаг из 17, где кандидат не хуже базы (|разность| ≤ 1e-9 — «равно»)."""
    L = evalu.window(evalu.pair_L(base, cand), h, "dev")  # b — база, a — кандидат (среднее по зёрнам)
    years = [y for y in range(2017, 2022)]
    yr, _ = m17.m17_by_year(L, ["a", "b"], years)
    T = m17.per_ticker(L, ["a", "b"], years)
    return {"years_not_worse": int((yr["a"] <= yr["b"] + 1e-9).sum()), "tickers_not_worse": int((T["a"] <= T["b"] + 1e-9).sum())}


def d1_full(k: str, h: int) -> float:
    """D1 full 2017–2025 ряда k (среднее по зёрнам)."""
    ds = [evalq.d1(evalq.align({"m": f}), ["m"], years=S.YEARS)["m"] for f in raw_frames(k, h)]
    return float(sum(ds) / len(ds))


def m17_without(k: str, h: int, kl: str, ticker: str | None) -> float:
    """М17 full версии (с КЛ kl) без бумаги `ticker` (None — все 17): диагностика, определение М17 не меняется (45)."""
    from models_v2.gl3v.t2ust import calc as ucalc
    L = evalu.pair_L(raw_frames(k, h), final_frames(k, h, kl))
    return ucalc.mean_without(ucalc.q_by_ticker(L, "a", S.YEARS), ticker)


def clear() -> None:
    _RAW.clear()
