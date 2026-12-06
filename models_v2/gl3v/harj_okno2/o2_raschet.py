"""HARJ-OKNO2: счёт окна движком клетки `harj_centr.ct_dvizhok` (как считается базовая K14; движок не правится). Период А — `CD.forecast(full)` на панели движка; якорь 2026 — `CD.forecast(years=(2026,))` на основной
панели до 03.02.2026 (правило `g3_god2026.py`, как `harj_centr --period-b`); тест 2019 — `CD.run_test`. Порог допуска движка (250 пар) на время вызова — 100 (`ok_raschet.guarded`, отступление карточки)."""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.harj_centr import ct_dvizhok as CD, ct_ohrana as CO
from models_v2.gl3v.harj_gl3 import g3_god2026 as G
from models_v2.gl3v.harj_okno import ok_ohrana as OH, ok_raschet as OR

from . import o2_spec as S

guarded, panels = OR.guarded, OR.panels  # порог 100 пар на время вызова (возвращается всегда); панели движка и основная до 03.02.2026 (начало данных 09.06.2014 проверяется)


def forecast_full(p: pd.DataFrame, c, h: int) -> pd.DataFrame:
    """Ряд full окна (годы 2017–2025) с порогом карточки."""
    return guarded(lambda: CD.forecast(p, c, h, "full")[0])


def forecast_test(p: pd.DataFrame, c, h: int) -> tuple:
    """(кадр, границы обучения) отдельного прогона теста 2019 с порогом карточки."""
    fr, info = guarded(lambda: CD.run_test(p, c, h))
    return fr, info["_train"]


def anchor_2026(p_ext: pd.DataFrame, c, h: int) -> pd.DataFrame:
    """Прогнозы якоря 2026 (дата прогноза в 2026, дата цели ≤ 03.02.2026); проверка якоря и охрана — до возврата."""
    def run():
        fr, info = CD.forecast(p_ext, c, h, "full", years=(S.K.YEAR_2026,))
        G.check_anchor(info, S.K.YEAR_2026, n_min=S.N_MIN_OKNO)
        return fr
    fr = guarded(run)
    fr = fr[(pd.to_datetime(fr["date"]).dt.year == S.K.YEAR_2026) & (pd.to_datetime(fr["tp"]) <= S.LIMIT)].reset_index(drop=True)
    OH.assert_frame(fr, f"{c.id} h{h} якорь 2026")
    return fr


def window_series(wid: str, p_full: pd.DataFrame, p_ext: pd.DataFrame) -> dict:
    """{'full','y2026','test','test_info'} по h для окна `wid`; нарушение допуска (меньше 100 пар, ранг) — исключение движка, подмены нет."""
    c, out = S.cell_of(wid), {"full": {}, "y2026": {}, "test": {}, "test_info": {}}
    for h in S.HORIZONS:
        out["full"][h] = forecast_full(p_full, c, h)
        out["y2026"][h] = anchor_2026(p_ext, c, h)
        out["test"][h], out["test_info"][h] = forecast_test(p_full, c, h)
    return out


def all_series(p_full: pd.DataFrame, p_ext: pd.DataFrame) -> dict:
    CO.guard_panel(p_ext)
    return {wid: window_series(wid, p_full, p_ext) for wid in S.IDS}


def write_series(R: dict) -> None:
    S.OUT.mkdir(parents=True, exist_ok=True)
    for wid, r in R.items():
        for h in S.HORIZONS:
            for kind in ("full", "y2026", "test"):
                r[kind][h].to_parquet(S.series_path(wid, h, kind), index=False)
            S.series_path(wid, h, "test_info").write_text(json.dumps(r["test_info"][h], ensure_ascii=False), encoding="utf-8")


def read_series() -> dict:
    R = {}
    for wid in S.IDS:
        R[wid] = {k: {} for k in ("full", "y2026", "test", "test_info")}
        for h in S.HORIZONS:
            for kind in ("full", "y2026", "test"):
                R[wid][kind][h] = pd.read_parquet(S.series_path(wid, h, kind))
            R[wid]["test_info"][h] = json.loads(S.series_path(wid, h, "test_info").read_text(encoding="utf-8"))
    return R
