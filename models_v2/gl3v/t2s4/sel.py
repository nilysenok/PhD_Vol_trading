"""T2S4/T2S3: калибровка на собственном ряде (37, правило (24) `kal.evalu.choose`), не меньшая эффективность (42, `stat.boot.ni_upper`), устойчивость (87).

Только сохранённые ряды; калибровка по закрытым парам (PIT, `kal.pit`); окно dev — строгое t⁺ ≤ 31.12.2021. Калибровка кандидата берётся с его же ряда (37):
кадры и метка ряда передаются явно, чужой ряд подставить нельзя (тест). Общий код обоих листов (XGBoost h22 и h1).
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.kal import calc as kcalc, evalu, spec as kspec
from models_v2.gl3v.stat import boot, series as sser
from models_v2.gl3v.t2s2 import sel as s2sel

KEYS = ["date", "ticker", "rv", "f"]
VARIANTS = ("KL1", "KL2", "KL3", "KL4", "KL6", "KL6b")  # КЛ5 нет (как в S2)
_RAW: dict = {}


def raw_frames(files: list, h: int) -> list:
    """Кадры по зёрнам со столбцами date, ticker, rv, f, tp. `files[i]` — список файлов зерна i (этапы dev, добавка full); строки позже 2025 не читаются."""
    key = (tuple(tuple(map(str, f)) for f in files), h)
    if key not in _RAW:
        P = kcalc._tp_table()[["date", "ticker", f"y{h}", f"tp{h}"]]
        out = []
        for fs in files:
            d = pd.concat([sser.read_frame(p) for p in fs], ignore_index=True)
            m = d.merge(P, on=["date", "ticker"], how="left")
            if m[f"tp{h}"].isna().any():
                raise ValueError("t⁺ не найдено")
            out.append(m.rename(columns={f"tp{h}": "tp"})[KEYS + ["tp"]])
        _RAW[key] = out
    return _RAW[key]


def cell_of(label: str, h: int) -> kspec.Cell:
    """Ячейка калибровки: поправки в ряде нет, варианты КЛ1–КЛ4, КЛ6, КЛ6b."""
    return kspec.Cell("XGBS", label, h, label, False, kspec.NO5, ())


def calibrated(raw: list, variant: str, label: str, h: int) -> list:
    c = cell_of(label, h)
    return [kcalc.calibrate(x, variant, c) for x in raw]


def final_frames(raw: list, kl: str, label: str, h: int) -> list:
    """Кадры версии с её КЛ (KL0 — исходные), только date, ticker, rv, f."""
    return [d[KEYS] for d in (raw if kl == "KL0" else calibrated(raw, kl, label, h))]


def rows_dev(raw: list, label: str, h: int) -> tuple:
    """(строки по вариантам на dev, выбранный вариант) — правило (24) на самом ряде."""
    rows = [{"variant": v} | evalu.check(evalu.pair_L(raw, calibrated(raw, v, label, h)), h, "dev") for v in VARIANTS]
    for r in rows:
        r["accepted"] = evalu.accepted(r)
    pick = evalu.choose({r["variant"]: r for r in rows})
    for r in rows:
        r["selected"] = r["variant"] == pick
    return rows, pick


def m17_pair(raw: list, fin: list, h: int, w: str) -> dict:
    """М17 и D1 версии (с КЛ) в окне w против её КЛ0."""
    return evalu.check(evalu.pair_L(raw, fin), h, w)


def ni(cand: list, base: list, h: int) -> dict:
    """(42): кандидат (простая, a) против базы (точная, b) на dev, B = 2000, seed 2811."""
    return boot.ni_upper(cand, base, h, "dev", boot.B_NI)


def steadiness(cand: list, base: list, h: int) -> dict:
    """(87): лет dev из 5 и бумаг из 17, где кандидат не хуже базы (без порога)."""
    return s2sel.steadiness(cand, base, h)


def evaluate(raw: list, label: str, base_fin: list, prev_fin: list | None, h: int) -> dict:
    """Решение (42) для ряда `raw` (метка `label`): КЛ на собственном ряде, потеря и граница против базы, устойчивость, справочно против последней принятой."""
    rows, pick = rows_dev(raw, label, h)
    cand = final_frames(raw, pick, label, h)
    r = ni(cand, base_fin, h)
    out = {"pick": pick, "cal_rows": rows, "ni": r, "steady": steadiness(cand, base_fin, h), "dev": m17_pair(raw, cand, h, "dev"), "accepted": bool(r["accepted"])}
    if prev_fin is not None:
        out["ni_prev"] = ni(cand, prev_fin, h)
    return out


def clear() -> None:
    _RAW.clear()
