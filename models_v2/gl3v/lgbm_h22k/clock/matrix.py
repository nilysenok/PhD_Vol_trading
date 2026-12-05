"""Матрица признаков ступени В21-CLOCK: панель dev (`lgbm_h22n.panel.build_panel`, строки t⁺ ≤ 31.12.2021) + индекс времени и/или рыночный блок; медианная подстановка и пары h22 — как `panel.build_matrix`.

Внешние ряды (RVI, IMOEX — `data/regen/gl3v_lgbm/vneshnie/iss_*_history.csv`, ключевая ставка — `cbr_keyrate_daily.csv`) читаются с предикатом при чтении: строки с датой ≤ 31.12.2021 и < 2026-03-02,
чтение останавливается на первом блоке строк после границы (`lgbm_h22v.vneshnie.read_ext` для RVI и IMOEX; свой читатель для ставки той же формы). Ступени (определения — `define.py`):
H22-80 = 23 собственных + ti_session; H22-81 = H22-80 + 9 столбцов блока; H22-82 = 234 действующих + ti_session; C80 = H22-80 с перемешанным ti_session; C81 = H22-80 + блок с сессии d − 252.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22k.clock import define as D
from models_v2.gl3v.lgbm_h22n import panel as P
from models_v2.gl3v.lgbm_h22v import vneshnie as V
from models_v2.gl3v.t3 import core

KR_FILE = "cbr_keyrate_daily.csv"


def read_keyrate() -> pd.Series:
    """Ключевая ставка ЦБ (%) по строкам таблицы; строки с датой ≤ 31.12.2021 и < 2026-03-02 (предикат при чтении, остановка на первом блоке после границы)."""
    parts = []
    for ch in pd.read_csv(V.EXT / KR_FILE, chunksize=400):
        ch["date"] = pd.to_datetime(ch["date"])
        keep = ch[(ch["date"] <= V.CUT) & (ch["date"] < V.LIMIT)]
        parts.append(keep)
        if len(keep) < len(ch):
            break
    s = pd.concat(parts).set_index("date")["key_rate_percent"].astype(float).sort_index()
    if len(s) and s.index.max() > V.CUT:
        raise SystemExit(f"отказ: ряд ставки содержит дату позже {V.CUT.date()}")
    return s


def inputs() -> tuple:
    """(RVI close, IMOEX close/high/low, ставка) — только строки ≤ 2021-12-31."""
    return V.read_ext("RVI")["close"], V.read_ext("IMOEX")[["close", "high", "low"]], read_keyrate()


def ext_files_sha() -> str:
    h = hashlib.sha256()
    for f in ("iss_RVI_history.csv", "iss_IMOEX_history.csv", KR_FILE):
        h.update(hashlib.sha256((V.EXT / f).read_bytes()).hexdigest().encode())
    return h.hexdigest()


def base_cols(stage: str) -> list:
    """Исходные столбцы ступени: 23 собственных (в порядке матрицы) или все 234 (H22-82)."""
    cols = data.feature_names("diss")
    return cols if stage == "H22-82" else [c for c in cols if c in data.OWN_FEATURES]


def new_columns(stage: str, cal: pd.DatetimeIndex, ins: tuple | None = None) -> pd.DataFrame:
    """Добавляемые столбцы ступени на сессиях cal (индекс — cal): ti_session и/или блок."""
    ti = D.time_index(cal)
    if stage == "C80":
        ti = D.shuffled(ti)
    out = pd.DataFrame({D.TI: ti.reindex(cal).to_numpy()}, index=cal)
    if stage in ("H22-81", "C81"):
        rvi, imoex, kr = ins or inputs()
        b = D.block(rvi, imoex, kr, cal)
        out = pd.concat([out, D.lagged(b) if stage == "C81" else b], axis=1)
    return out


def build(root, stage: str, log: list | None = None, ins: tuple | None = None) -> tuple:
    """(pr, X, y, cols): как `panel.build_matrix`; столбцы — по ступени."""
    if stage not in D.ALL:
        raise ValueError(f"ступень {stage!r} вне определения")
    pn = P.build_panel(root, log)
    cal = pd.DatetimeIndex(np.sort(pn["date"].unique()))
    new = new_columns(stage, cal, ins)
    for c in new.columns:
        pn[c] = new[c].reindex(pn["date"]).to_numpy()
    cols = base_cols(stage) + list(new.columns)
    data._median_fill(pn, cols)
    pr = data.pairs(pn, P.H, "O").reset_index(drop=True)
    core.assert_no_harj(cols)
    X = np.nan_to_num(pr[cols].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    P.guard(pr)
    return pr, X, np.log(pr["y"].to_numpy(float) + core.EPS), cols


def coverage(root, stage: str = "H22-81") -> pd.DataFrame:
    """Покрытие блока до подстановки медианы: доля пропусков в столбце по строкам-парам (все, обучение шага 2017 …2021: пары с t⁺ ≤ 31.12.(Y−2)); для раскрытия в отчёте."""
    pn = P.build_panel(root)
    cal = pd.DatetimeIndex(np.sort(pn["date"].unique()))
    new = new_columns(stage, cal)
    for c in new.columns:
        pn[c] = new[c].reindex(pn["date"]).to_numpy()
    pr = data.pairs(pn, P.H, "O").reset_index(drop=True)
    rows = []
    for c in D.BLOCK:
        r = {"столбец": c, "пропусков_все_%": 100 * float(pr[c].isna().mean())}
        for Y in (2017, 2018, 2019, 2020, 2021):
            m = pr["tp"] <= pd.Timestamp(Y - 2, 12, 31)
            r[f"обучение_{Y}_%"] = 100 * float(pr.loc[m, c].isna().mean()) if m.any() else float("nan")
        r["первая_дата_значения"] = str(pn.loc[pn[c].notna(), "date"].min().date())
        rows.append(r)
    return pd.DataFrame(rows)


def rows_sha(pr: pd.DataFrame) -> str:
    """sha256 строк пар (бумага, дата, цель) — одни и те же у всех ступеней и у h22s."""
    return hashlib.sha256(pd.util.hash_pandas_object(pr[["ticker", "date", "y"]], index=False).to_numpy().tobytes()).hexdigest()


def matrix_sha(X: np.ndarray, y: np.ndarray, cols: list) -> str:
    h = hashlib.sha256("|".join(cols).encode())
    h.update(np.ascontiguousarray(X).tobytes())
    h.update(np.ascontiguousarray(y).tobytes())
    return h.hexdigest()
