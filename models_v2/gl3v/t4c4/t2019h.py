"""Р4-T2019H: гибрид на тесте 2019. h1 — D1 (C2) над B0 = L годовым шагом Y = 2019 (обучение: пары с t⁺ ≤ 2018-12-31); h5, h22 — резерв (47), побитная копия.

Спецификация — `docs/otchety/gl3v/TAB/T2019/T2019_HYB_SPEC.md`. D1 — `t4c3.h1.d1_walk` (тот же код, что у `t4c4.h1k`), не правится. Состояние `xD` — склад M10, чтение с фильтром date ≤ 2019-12-31.
Месячных переобучений (как в T4 full) нет: они видели бы пары 2019 (толкование (46), решение владельца «не смешивать тест 2019 и полную выборку»).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import wf
from models_v2.gl3v.kal import calc as kcalc
from models_v2.gl3v.t4 import c1_stage as S
from models_v2.gl3v.t4c2 import m10full as MF
from models_v2.gl3v.t4c3 import h1 as H1

YEAR, N_ROWS, N_TICKERS = 2019, 4284, 17
FROM, END_TEST, TRAIN_END = pd.Timestamp("2017-01-01"), pd.Timestamp("2019-12-31"), pd.Timestamp("2018-12-31")
B0_SERIES = "T3c5.F2f"  # наиболее точная LightGBM h1 (t4c4.chan.DECLARED[1]["L"])
RESERVE = {5: ("T2019.HARC.both", "HAR-C"), 22: ("T2019.LGB.both", "LightGBM")}  # (63): h5 — HAR-C, h22 — LightGBM


def load_inputs() -> tuple:
    """(t⁺ панели, состояния xD): оба обрезаны на 2019-12-31 при чтении/сразу после (данные ≥ 2020 в кадр не входят)."""
    tp = kcalc._tp_table()[["date", "ticker", "tp1"]]
    tp = tp[(tp["date"] >= FROM) & (tp["date"] <= END_TEST)].rename(columns={"tp1": "tp"})
    m10 = pd.read_parquet(MF.OUT, columns=["date", "ticker", "xD"], filters=[("date", "<=", END_TEST)])
    m10["date"] = pd.to_datetime(m10["date"])
    return tp.assign(date=pd.to_datetime(tp["date"])), m10


def pair_frame(lframe: pd.DataFrame, tp: pd.DataFrame, m10: pd.DataFrame) -> pd.DataFrame:
    """Кадр пар: date, ticker, tp, y (= rv), lf0 (= ln B0), xD; даты FROM…END_TEST; y > 0. Нехватка t⁺ — отказ."""
    d = lframe[(lframe["date"] >= FROM) & (lframe["date"] <= END_TEST)]
    d = d.assign(date=pd.to_datetime(d["date"])).rename(columns={"rv": "y"})
    d = d[d["y"] > 0].merge(tp, on=["date", "ticker"], how="left").merge(m10, on=["date", "ticker"], how="left")
    if d["tp"].isna().any() or (d["tp"] <= d["date"]).any():
        raise ValueError("t⁺ не найдено или t⁺ ≤ даты")
    d["lf0"] = np.log(d["f"].to_numpy(float))
    return d.sort_values(["date", "ticker"]).reset_index(drop=True)[["date", "ticker", "tp", "y", "lf0", "xD"]]


def steps(fr: pd.DataFrame) -> list:
    """Годовые шаги 2017, 2018, 2019 (режим purged): обучение шага Y — пары с t⁺ ≤ 31.12.(Y−1)."""
    return [st for y in (2017, 2018, YEAR) for st in [wf.split(fr, y, freq="Y")] if len(st.test)]


def forecast(fr: pd.DataFrame, build=steps) -> np.ndarray:
    """ln F по всем строкам кадра (шаги, построенные `build`); строки 2019 — прогноз гибрида."""
    return H1.d1_walk(fr, build(fr), fr["lf0"].to_numpy(float), fr["xD"].to_numpy(float))


def n_train_sessions(fr: pd.DataFrame) -> int:
    """Сессий со состоянием в обучении шага 2019 (нужно ≥ 252, иначе D1 тихо вернул бы базу)."""
    st = steps(fr)[-1]
    tr = st.train[np.isfinite(fr["xD"].to_numpy(float)[st.train])]
    return S.nses(fr, tr)


def pit_check(fr: pd.DataFrame, build=steps) -> float:
    """max |Δ ln F| на 2019 при утроении y у пар с t⁺ > 2018-12-31 (не закрытых к шагу 2019); честный путь — 0,0."""
    base = forecast(fr, build)
    open_ = (fr["tp"] > TRAIN_END).to_numpy()
    alt = fr.assign(y=np.where(open_, fr["y"].to_numpy(float) * 3.0, fr["y"].to_numpy(float)))
    m = (fr["date"].dt.year == YEAR).to_numpy()
    return float(np.abs(forecast(alt, build)[m] - base[m]).max())


def hybrid_frame(lframe: pd.DataFrame, tp: pd.DataFrame, m10: pd.DataFrame) -> pd.DataFrame:
    """Кадр прогноза гибрида h1 на 2019: date, ticker, rv, f. Отказ: PIT не побитный, обучение < 252 сессий, не 4 284 строки / 17 бумаг."""
    fr = pair_frame(lframe, tp, m10)
    if (p := pit_check(fr)) != 0.0:
        raise RuntimeError(f"PIT-сверка шага 2019 не побитная: {p}")
    if (n := n_train_sessions(fr)) < S.MIN_CORR:
        raise RuntimeError(f"обучение D1 шага 2019: {n} сессий < {S.MIN_CORR}")
    m = (fr["date"].dt.year == YEAR).to_numpy()
    out = fr.loc[m, ["date", "ticker", "y"]].rename(columns={"y": "rv"}).assign(f=np.exp(forecast(fr)[m])).reset_index(drop=True)
    if len(out) != N_ROWS or out["ticker"].nunique() != N_TICKERS:
        raise RuntimeError(f"тест 2019: {len(out)} строк, {out['ticker'].nunique()} бумаг; ожидается {N_ROWS} и {N_TICKERS}")
    return out


def reserve_ok(res: pd.DataFrame, src: pd.DataFrame) -> bool:
    """Ряд резерва — побитная копия ряда модели теста 2019."""
    return bool(res.equals(src))
