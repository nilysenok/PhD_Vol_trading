"""Р5-SIMPLGB: калибровка на собственном ряде (37, правило (24) `kal.evalu.choose`), не меньшая эффективность (42, `stat.boot.ni_upper`),
устойчивость (87). Только сохранённые ряды; калибровка — по закрытым парам (PIT, `kal.pit`); окно dev — строгое t⁺ ≤ 31.12.2021."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.kal import calc as kcalc, evalu, spec as kspec
from models_v2.gl3v.stat import boot, series as sser
from models_v2.gl3v.t3s2 import spec as S

_RAW: dict = {}
KEYS = ["date", "ticker", "rv", "f"]


def cell_of(k: str) -> kspec.Cell:
    """Ячейка калибровки ряда k: поправки в ряде нет, варианты КЛ1–КЛ4, КЛ6, КЛ6b."""
    return kspec.Cell("LGB", S.series_id(k), S.H, S.series_id(k), False, kspec.NO5, ())


def raw_frames(k: str, window: str = "dev") -> list:
    """Кадры по зёрнам со столбцами date, ticker, rv, f, tp. База — готовые ряды `Us.L4`; кандидат: dev — шаги 2017–2021, full — плюс добавка 2022–2025."""
    if (k, window) not in _RAW:
        P = kcalc._tp_table()[["date", "ticker", f"y{S.H}", f"tp{S.H}"]]
        stages = ["dev"] + (["full"] if window == "full" and k != S.BASE_ID else [])
        out = []
        for i in range(len(S.SEEDS)):
            d = pd.concat([sser.read_frame(S.paths(k, st)[i]) for st in stages], ignore_index=True)
            m = d.merge(P, on=["date", "ticker"], how="left")
            if m[f"tp{S.H}"].isna().any():
                raise ValueError(f"{k}: t⁺ не найдено")
            out.append(m.rename(columns={f"tp{S.H}": "tp"})[KEYS + ["tp"]])
        _RAW[(k, window)] = out
    return _RAW[(k, window)]


def calibrated(k: str, variant: str, window: str = "dev") -> list:
    """Калиброванные кадры ряда k — только по его собственным кадрам (37)."""
    c = cell_of(k)
    return [kcalc.calibrate(x, variant, c) for x in raw_frames(k, window)]


def final_frames(k: str, kl: str, window: str = "dev") -> list:
    src = raw_frames(k, window) if kl == "KL0" else calibrated(k, kl, window)
    return [d[KEYS] for d in src]


def rows_dev(k: str) -> tuple:
    """(строки по вариантам на dev, выбранный вариант) — правило (24) на собственном ряде k."""
    rows = [{"variant": v} | evalu.check(evalu.pair_L(raw_frames(k), calibrated(k, v)), S.H, "dev") for v in S.VARIANTS]
    for r in rows:
        r["accepted"] = evalu.accepted(r)
    pick = evalu.choose({r["variant"]: r for r in rows})
    for r in rows:
        r["selected"] = r["variant"] == pick
    return rows, pick


def m17_pair(k: str, kl: str, window: str) -> dict:
    """М17 и D1 версии (с её КЛ) в окне против её КЛ0 (`evalu.check`)."""
    return evalu.check(evalu.pair_L(raw_frames(k, window), final_frames(k, kl, window)), S.H, window)


def ni(cand: list, base: list) -> dict:
    """(42): кандидат против базы на dev, B = 2000, seed 2811."""
    return boot.ni_upper(cand, base, S.H, "dev", boot.B_NI)


def robust(cand: list, base: list) -> dict:
    """(87): число лет dev (из 5) и бумаг (из 17), где М17 кандидата не выше М17 базы; без порога."""
    L = evalu.window(evalu.pair_L(base, cand), S.H, "dev")  # pair_L(base, alt): a — alt (кандидат), b — base
    yr, _ = m17.m17_by_year(L, ["a", "b"], list(S.DEV_YEARS))
    tk = m17.per_ticker(L, ["a", "b"], list(S.DEV_YEARS))
    return {"years_ok": int((yr["a"] <= yr["b"]).sum()), "years_n": int(len(yr)), "tickers_ok": int((tk["a"] <= tk["b"]).sum()), "tickers_n": int(len(tk))}


def clear() -> None:
    _RAW.clear()
