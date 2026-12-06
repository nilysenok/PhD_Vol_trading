"""HARJ-OKNO: счёт окна движком `harj_pod` (движок не правится). Период А — `E.forecast(full)` на панели движка; якорь 2026 — `harj_gl3.g3_god2026.run_anchor` на основной панели до 03.02.2026;
тест 2019 — `E.run_test`. Порог допуска движка (250 пар) на время вызова заменяется на 100 (`pd_spec.N_MIN`, карточка); `mock.patch` возвращает его и при исключении — проверяется утверждением."""
from __future__ import annotations

import json
from unittest import mock

import pandas as pd

from models_v2.gl3v.harj_gl3 import g3_god2026 as G, g3_ohrana as O
from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from models_v2.gl3v.harj_pod import pd_dvizhok as E, pd_spec as P

from . import ok_spec as S


def panels() -> tuple:
    """(панель full движка до 31.12.2025, основная панель до 03.02.2026): расширяющееся окно начинается 09.06.2014 (проверяется)."""
    pf, pe = D.load_panel("full"), O.read_panel()
    if pf["date"].min() != S.DATA_START or pe["date"].min() != S.DATA_START:
        raise ValueError(f"начало данных {pf['date'].min().date()} ≠ {S.DATA_START.date()}: окно OK.RAS задано от начала данных 09.06.2014")
    return pf, pe


def guarded(fn, *args):
    """Вызов `fn` с порогом допуска карточки (100 пар вместо 250); порог возвращается всегда и проверяется."""
    old = P.N_MIN
    with mock.patch.object(P, "N_MIN", S.N_MIN_OKNO):
        res = fn(*args)
    assert P.N_MIN == old, "порог движка не возвращён после вызова"
    return res


def forecast_full(p: pd.DataFrame, c: P.Cell, h: int) -> pd.DataFrame:
    """Ряд full клетки окна (годы `pd_spec.FULL_YEARS`, обычно 2017–2025) с порогом карточки."""
    return guarded(lambda: E.forecast(p, c, h, "full")[0])


def forecast_test(p: pd.DataFrame, c: P.Cell, h: int) -> tuple:
    """(кадр, границы обучения) отдельного прогона теста 2019 с порогом карточки."""
    fr, info = guarded(lambda: E.run_test(p, c, h))
    return fr, info["_train"]


def anchor_2026(p_ext: pd.DataFrame, c: P.Cell, h: int) -> pd.DataFrame:
    """Прогнозы якоря 2026 (дата прогноза в 2026, дата цели ≤ 03.02.2026); проверка якоря — с порогом карточки."""
    def run():
        fr, info = G.run_anchor(p_ext, c, h, S.K.YEAR_2026)
        G.check_anchor(info, S.K.YEAR_2026, n_min=S.N_MIN_OKNO)
        return fr
    fr = guarded(run)
    fr = fr[(fr["date"].dt.year == S.K.YEAR_2026) & (fr["tp"] <= S.LIMIT)]
    return fr[S.CORE_COLS].reset_index(drop=True)


def window_series(wid: str, p_full: pd.DataFrame, p_ext: pd.DataFrame) -> dict:
    """{'full': {h: кадр}, 'y2026': {h: кадр}, 'test': {h: кадр}, 'test_info': {h: границы обучения}} окна `wid`. Нарушение допуска (меньше 100 пар, ранг) — исключение движка, подмены нет."""
    c, out = S.cell_of(wid), {"full": {}, "y2026": {}, "test": {}, "test_info": {}}
    for h in S.HORIZONS:
        out["full"][h] = forecast_full(p_full, c, h)
        out["y2026"][h] = anchor_2026(p_ext, c, h)
        out["test"][h], out["test_info"][h] = forecast_test(p_full, c, h)
    return out


def all_series(p_full: pd.DataFrame, p_ext: pd.DataFrame) -> dict:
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
