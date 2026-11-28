"""Р4-T23S: калибровка на собственном ряде (37, правило (24) `kal.evalu.choose`), не меньшая эффективность (42, `stat.boot.ni_upper`).
Только сохранённые ряды; калибровка — по закрытым парам (PIT, `kal.pit`); окно dev — строгое t⁺ ≤ 31.12.2021 (`kal.evalu.window`)."""
from __future__ import annotations

from models_v2.gl3v.common import evalq
from models_v2.gl3v.kal import calc as kcalc, evalu, spec as kspec
from models_v2.gl3v.stat import boot, series as sser
from models_v2.gl3v.us import spec as S

_RAW: dict = {}
KEYS = ["date", "ticker", "rv", "f"]


def cell_of(k: str) -> kspec.Cell:
    """Ячейка калибровки: поправки в ряде нет, варианты КЛ1–КЛ4, КЛ6, КЛ6b (КЛ5 нет)."""
    return kspec.Cell(S.CAND[k][0] if k in S.CAND else "BASE", S.series_id(k), S.H, S.series_id(k), False, kspec.NO5, ())


def raw_frames(k: str) -> list:
    """Кадры (по зёрнам) ряда k со столбцами date, ticker, rv, f, tp; строки позже 2025 не читаются."""
    if k not in _RAW:
        P = kcalc._tp_table()[["date", "ticker", f"y{S.H}", f"tp{S.H}"]]
        out = []
        for p in S.paths(k):
            m = sser.read_frame(p).merge(P, on=["date", "ticker"], how="left")
            if m[f"tp{S.H}"].isna().any():
                raise ValueError(f"{k}: t⁺ не найдено")
            out.append(m.rename(columns={f"tp{S.H}": "tp"})[KEYS + ["tp"]])
        _RAW[k] = out
    return _RAW[k]


def calibrated_tp(k: str, variant: str) -> list:
    """Калиброванные кадры (по зёрнам) со столбцом tp."""
    c = cell_of(k)
    return [kcalc.calibrate(x, variant, c) for x in raw_frames(k)]


def final_frames(k: str, kl: str) -> list:
    """Кадры версии с её КЛ (KL0 — исходные), только date, ticker, rv, f."""
    src = raw_frames(k) if kl == "KL0" else calibrated_tp(k, kl)
    return [d[KEYS] for d in src]


def rows_dev(k: str) -> tuple:
    """(строки по вариантам на dev, выбранный вариант) — правило (24) на самом ряде k."""
    rows = [{"variant": v} | evalu.check(evalu.pair_L(raw_frames(k), calibrated_tp(k, v)), S.H, "dev") for v in S.VARIANTS]
    for r in rows:
        r["accepted"] = evalu.accepted(r)
    pick = evalu.choose({r["variant"]: r for r in rows})
    for r in rows:
        r["selected"] = r["variant"] == pick
    return rows, pick


def m17_pair(k: str, kl: str, w: str) -> dict:
    """М17 и D1 версии (с её КЛ) в окне w против её КЛ0 (`evalu.check`: M17, M17_KL0, D1, …)."""
    return evalu.check(evalu.pair_L(raw_frames(k), final_frames(k, kl)), S.H, w)


def ni(cand: list, base: list) -> dict:
    """(42): кандидат (простая) против последней принятой (точная) на dev, B = 2000, seed 2811."""
    return boot.ni_upper(cand, base, S.H, "dev", boot.B_NI)


def d1_full(k: str) -> float:
    """D1 full 2017–2025 исходного ряда k (среднее по зёрнам), как у T1/T2 full."""
    ds = [evalq.d1(evalq.align({"m": f}), ["m"], years=S.YEARS)["m"] for f in raw_frames(k)]
    return float(sum(ds) / len(ds))


def clear() -> None:
    _RAW.clear()
