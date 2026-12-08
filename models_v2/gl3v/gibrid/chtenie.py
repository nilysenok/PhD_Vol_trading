"""Чтение рядов и файлов потерь трёх закрытых компонент (HAR-J, LightGBM, XGBoost) для гибрида (Z01).

`python3 -m models_v2.gl3v.gibrid.chtenie --check` — сверка с числами записок до 6 знака (код возврата 0 — только при полном совпадении).
Перед чтением каждого файла проверяется sha256 по записке компоненты; даты прогноза и цели позже 27.02.2026 — отказ (охрана данных).
"""
from __future__ import annotations

import sys

import pandas as pd

from . import metr, puti
from ..common.m17 import M17Refusal, N_TICKERS

GRANICA = pd.Timestamp("2026-02-27")
SHA_LOG: dict = {}  # имя файла → (sha256, ожидаемый, путь)
_EXP: dict = {}


class ShaMismatch(Exception):
    """sha256 файла не совпал с запиской компоненты (или файла нет в записке)."""


def chitat(path, comp: str) -> pd.DataFrame:
    """parquet с проверкой sha256 по записке `comp` и охраной дат."""
    if comp not in _EXP:
        _EXP[comp] = puti.ozhidaemye(comp)
    s, ozhid = puti.sha256(path), _EXP[comp].get(path.name)
    SHA_LOG[path.name] = (s, ozhid, str(path))
    if s != ozhid:
        raise ShaMismatch(f"{path.name}: sha256 {s} ≠ записка {ozhid}")
    d = pd.read_parquet(path)
    if d["date"].max() > GRANICA or d["tp"].max() > GRANICA:
        raise ValueError(f"{path.name}: даты после {GRANICA.date()} — охрана данных")
    return d


def _poteri_iz_ryada(ry: pd.DataFrame) -> pd.DataFrame:
    """Файла потерь нет (HAR-J Y2026): QLIKE из f и rv, пусто при rv ≤ 0."""
    p = ry.copy()
    ok = p["rv"] > 0
    p["loss"] = metr.qlike(p["f"], p["rv"])
    p.loc[~ok, "loss"] = float("nan")
    p["god"] = p["date"].dt.year
    p["tp_le_2025"] = p["tp"] <= metr.KONEC_B
    return p


def zagruzit(comp: str, period: str, h: int, bez_signala: bool = False, klyuch: str | None = None):
    """(ряд, потери) компоненты; потери для Y2026 — по правилу «строки 2026 года, rv > 0» (v_m17 переопределён)."""
    if comp == "harj":
        ry = chitat(puti.harj(period, h), comp)
        po = None if period == "Y2026" else chitat(puti.harj(period, h, True), comp)
    elif comp == "lgbm":
        k = klyuch or puti.lgbm_key(period, h, bez_signala)
        ry, po = chitat(puti.lgbm("ryad", k), comp), chitat(puti.lgbm("poteri", k), comp)
    elif comp == "xgb":
        if period == "Y2026":
            return None, None
        ry, po = chitat(puti.xgb(period, h), comp), chitat(puti.xgb(period, h, True), comp)
    else:
        raise ValueError(comp)
    po = _poteri_iz_ryada(ry) if po is None else po
    if period == "Y2026":
        po = po.copy()
        po["v_m17"] = (po["rv"] > 0) & po["loss"].notna()
    return ry, po


def zerna(period: str, h: int = 5, klyuch: str | None = None) -> pd.DataFrame:
    """Зёрна LightGBM h5 (seed 42/43/44) широко: ticker, date, f_z42…"""
    z = chitat(puti.lgbm("zerna", klyuch or f"{period}_h{h}"), "lgbm")
    w = z.pivot(index=["ticker", "date"], columns="seed", values="f")
    w.columns = [f"f_lgbm_z{s}" for s in w.columns]
    return w.reset_index()


def sovpadenie_ryada(ry: pd.DataFrame, po: pd.DataFrame) -> int:
    """Число строк, где ряд и потери расходятся по f или rv (ключи — ticker, date)."""
    m = ry.merge(po, on=["ticker", "date"], how="outer", suffixes=("", "_p"), indicator=True)
    if (m["_merge"] != "both").any():
        return int((m["_merge"] != "both").sum())
    return int(((m["f"] != m["f_p"]) | (m["rv"] != m["rv_p"])).sum())


def m17_files(po: pd.DataFrame, chtenie: str = "A") -> float:
    """М17 по файлу потерь: строки `v_m17` (Б — плюс `tp_le_2025`), среднее `loss` бумаги, затем по 17 бумагам."""
    m = po["v_m17"] & (po["tp_le_2025"] if chtenie == "B" else True)
    q = po[m].groupby("ticker")["loss"].mean()
    if len(q) != N_TICKERS:
        raise M17Refusal(f"бумаг {len(q)} из {N_TICKERS}")
    return float(q.mean())


def m17_period2(po_full: pd.DataFrame, po_y: pd.DataFrame) -> float:
    """Период «до 03.02.2026»: строки М17 full и строки Y2026 с rv > 0, одно среднее по бумаге."""
    both = pd.concat([po_full[po_full["v_m17"]], po_y[po_y["v_m17"]]])
    q = both.groupby("ticker")["loss"].mean()
    if len(q) != N_TICKERS:
        raise M17Refusal(f"бумаг {len(q)} из {N_TICKERS}")
    return float(q.mean())


def main(argv: list) -> int:
    if argv[1:] == ["--check"]:
        from .sverka_zapisok import run
        return run()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
