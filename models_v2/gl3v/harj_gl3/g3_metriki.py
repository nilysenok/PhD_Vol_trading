"""HARJ-GLAVA3: метрики. Определения — функции проекта, не копии: QLIKE и М17 — `common.evalq`/`common.m17` (через `harj_itog2.i2_metr`), RMSE и MAE — `tab3.metr` (MET_SPEC.md: уровни RV, ×10⁴, пул строк).
Здесь — только выбор строк: ГОД — по ДАТЕ ПРОГНОЗА (столбец `date`), строки rv ≤ 0 исключаются у всех метрик одинаково, 2026 в средние 2017–2025 не входит."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17
from models_v2.gl3v.harj_itog2 import i2_metr as IM
from models_v2.gl3v.tab3 import metr as TM

from . import g3_konst as K, g3_ohrana as O


def clean(fr: pd.DataFrame, years=None) -> pd.DataFrame:
    """Строки с rv > 0 и (если задано) годом даты прогноза из `years`; прогноз обязан быть конечным и > 0."""
    d = fr.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["rv"] > 0]
    if years is not None:
        d = d[d["date"].dt.year.isin(list(years))]
    if not (np.isfinite(d["f"]).all() and (d["f"] > 0).all()):
        raise ValueError("прогноз не конечен или ≤ 0")
    return d.reset_index(drop=True)


def m17_years(fr: pd.DataFrame, years) -> float:
    """М17 по строкам с годом даты прогноза из `years` (внутри бумаги — пул строк этих лет)."""
    return IM.m17(fr, years=list(years))


def year_table(fr: pd.DataFrame, h: int) -> pd.DataFrame:
    """Годы 2017–2025 по дате прогноза: М17 года, пул года, число строк, цель таблицы 3.2, отклонения от цели в %. Итоги — в attrs (M17_window, mean_of_years, D1, n_rows)."""
    yr = IM.year_rows(fr, h)
    t = yr.rename(columns={"по_бумагам_М17_года": "qlike_m17", "по_годам_пул_года": "qlike_pul", "цель_табл_3.2": "цель"})
    c = clean(fr, K.YEARS)
    n = c.groupby(c["date"].dt.year).size()  # год — по дате ПРОГНОЗА
    t["n_строк"] = [int(n.get(y, 0)) for y in t["год"]]
    t["откл_m17_%"] = 100.0 * (t["qlike_m17"] / t["цель"] - 1.0)
    t["откл_pul_%"] = 100.0 * (t["qlike_pul"] / t["цель"] - 1.0)
    t.attrs.update(yr.attrs, n_rows=int(n.sum()))
    return t


def nine_mean(t: pd.DataFrame, col: str) -> float:
    """Простое среднее девяти годовых 2017–2025 столбца `col`; строки других лет (2026) в среднее не входят; девяти лет нет — ошибка."""
    s = t[t["год"].isin(K.YEARS)][col]
    if len(s) != len(K.YEARS):
        raise ValueError(f"лет в среднем {len(s)} из {len(K.YEARS)}")
    return float(s.mean())


def row_2026(fr: pd.DataFrame) -> dict:
    """Строка «январь–февраль 2026»: прогнозы с датой прогноза в 2026 году и датой цели ≤ 03.02.2026. Пул строк, М17 (NaN, если бумаг не 17), число строк и бумаг."""
    d = fr.copy()
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    O.assert_limit(d["date"], "строка 2026: дата прогноза")
    O.assert_limit(d["tp"], "строка 2026: дата цели")
    d = d[(d["date"].dt.year == K.YEAR_2026) & (d["tp"] <= K.LIMIT) & (d["rv"] > 0)]
    nrep = int(d["repl"].sum()) if "repl" in d.columns else float("nan")  # замены фильтром движка (признак `repl`) среди тех же строк; нет признака — NaN, не 0
    if not len(d):
        return {"n_строк": 0, "n_бумаг": 0, "n_замен": nrep, "qlike_pul": float("nan"), "qlike_m17": float("nan")}
    L = evalq.align({"a": d[["date", "ticker", "rv", "f"]]})
    T = m17.per_ticker(L, ["a"], [K.YEAR_2026])
    nt = len(T)
    return {"n_строк": int(len(L)), "n_бумаг": nt, "n_замен": nrep, "qlike_pul": float(L["a"].mean()), "qlike_m17": float(m17.m17(T)["a"]) if nt == m17.N_TICKERS else float("nan")}


def level_metrics(fr: pd.DataFrame, years=K.YEARS) -> dict:
    """QLIKE М17 full, RMSE и MAE × 10⁴ на уровнях RV (пул строк), рядом — по бумагам и RMSE на ln RV (диагностика). Строки: rv > 0, год даты прогноза из `years`."""
    d = clean(fr, years)
    rv, F = d["rv"].to_numpy(float), d["f"].to_numpy(float)[:, None]
    return {"n": int(len(d)), "qlike_m17": IM.m17(fr, years=list(years)), "rmse_e4": TM.rmse(rv, F), "mae_e4": TM.mae(rv, F),
            "rmse_e4_bumaga": TM.by_ticker(d, rv, F, TM.rmse), "mae_e4_bumaga": TM.by_ticker(d, rv, F, TM.mae), "rmse_ln_diag": TM.rmse_log(rv, F)}


def test2019(fr: pd.DataFrame, h: int) -> dict:
    """Тест 2019 — ТОЛЬКО отдельный прогон: все строки кадра обязаны иметь anchor == 'test2019' (срез общего ряда отвергается); М17 2019, М17 валидации 2018, строки."""
    if "anchor" not in fr.columns or set(fr["anchor"].unique()) != {"test2019"}:
        raise ValueError(f"h{h}: это не отдельный прогон теста 2019 (anchor != 'test2019')")
    d19, d18 = clean(fr, [2019]), clean(fr, [2018])
    return {"qlike_2019": m17_years(fr, [2019]), "n_2019": int(len(d19)), "qlike_2018": m17_years(fr, [2018]), "n_2018": int(len(d18))}
