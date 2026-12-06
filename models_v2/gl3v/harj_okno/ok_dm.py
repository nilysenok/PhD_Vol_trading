"""HARJ-OKNO: тест Дибольда — Мариано окна против базового OK.W55 (карточка, п. 4). Знак: d = потеря базового − потеря окна; d > 0 — окно лучше (как в `stat.core`). Строки — общие у двух окон (`evalq.align` строго).
Вариант «карточка»: d_t — среднее по бумагам даты прогноза; дисперсия Ньюи — Уэста, ядро Бартлетта, h − 1 лагов; поправка Харви — Лейборна — Ньюболда; t(T − 1), двусторонний, 5 %.
Вариант «проект» (`models_v2/gl3v/stat/core.py`, Ж-314 (45)): D_t = Σ_i (потеря_b − потеря_a)/(17·n_i), лаг h − 1 + ⌈4·(T/100)^{2/9}⌉, HLN; здесь рядом двусторонний p. Ядро и HLN — функции `stat.core`, не копии."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps

from models_v2.gl3v.common import evalq
from models_v2.gl3v.stat import core as C

from . import ok_metriki as MK, ok_spec as S

ALPHA = 0.05
NAN = float("nan")
# numpy 2.0.2 на macOS (Accelerate): скалярное произведение `xc @ xc` в `stat.core.nw_lrv` выставляет ложные флаги FP-ошибок (divide by zero / overflow / invalid) при конечных данных; значение верное —
# сверено с `math.fsum` до 4e-16 (тест `test_nw_lrv_equals_fsum`). Предупреждения гасятся только вокруг этих вызовов; конечность результата проверяется ниже явно.
QUIET = dict(all="ignore")


def pair_L(fr_w: pd.DataFrame, fr_b: pd.DataFrame) -> pd.DataFrame:
    """Потери окна `a` и базового `b` на общих строках (выравнивание строгое: иначе KeyMismatch)."""
    cols = ["date", "ticker", "rv", "f"]
    return evalq.align({"a": fr_w[cols], "b": fr_b[cols]})


def dm_stat(d: np.ndarray, h: int, lag: int) -> dict:
    """DM по ряду d: среднее, дисперсия Ньюи — Уэста (`lag`), HLN, p по t(T − 1) двусторонний. Вырожденная дисперсия — NaN."""
    d = np.asarray(d, dtype=float)
    T, mean = len(d), float(np.mean(d))
    with np.errstate(**QUIET):
        lrv = C.nw_lrv(d, lag)
    if not np.isfinite(mean):
        raise ValueError("DM: ряд d не конечен")
    acf1 = acf_lag1(d)
    if not lrv > 0.0:
        return {"T": T, "lag": lag, "mean_d": mean, "dm": NAN, "dm_hln": NAN, "p2": NAN, "acf1": acf1}
    dm = mean / math.sqrt(lrv / T)
    hln = dm * C.hln_factor(T, h)
    return {"T": T, "lag": lag, "mean_d": mean, "dm": dm, "dm_hln": hln, "p2": float(2.0 * sps.t.sf(abs(hln), T - 1)), "acf1": acf1}


def acf_lag1(d: np.ndarray) -> float:
    """Автокорреляция ряда d_t на лаге 1 (Пирсон по парам (d_t, d_{t+1})); NaN, если ряд постоянен или короче трёх."""
    d = np.asarray(d, dtype=float)
    if len(d) < 3 or np.ptp(d) == 0.0 or np.ptp(d[1:]) == 0.0 or np.ptp(d[:-1]) == 0.0:
        return NAN
    return float(np.corrcoef(d[1:], d[:-1])[0, 1])


def d_card(L: pd.DataFrame) -> np.ndarray:
    """Вариант карточки: средняя по бумагам даты разность потерь (база − окно), по возрастанию даты."""
    return (L["b"] - L["a"]).groupby(L["date"]).mean().sort_index().to_numpy(float)


def card(L: pd.DataFrame, h: int) -> dict:
    return dm_stat(d_card(L), h, h - 1)


def project(L: pd.DataFrame, h: int) -> dict:
    """Вариант проекта: ряд D_t и лаг `stat.core`; p двусторонний рядом с односторонним `p1` проекта (H1 «окно лучше»)."""
    D = C.d_series(L).to_numpy(float)
    if not np.isfinite(D).all():
        raise ValueError("DM (проект): ряд D_t не конечен")
    with np.errstate(**QUIET):
        r = C.dm_from_d(D, h)
    p2 = NAN if r["degenerate"] else float(2.0 * sps.t.sf(abs(r["dm_hln"]), r["T"] - 1))
    return {"T": r["T"], "lag": r["lag"], "mean_d": r["mean_d"], "dm": r["dm"], "dm_hln": r["dm_hln"], "p2": p2, "p1_proekt": r["p1"], "acf1": acf_lag1(D)}


def verdict(r: dict) -> str:
    if not r["p2"] < ALPHA:
        return "нет"
    return "лучше" if r["mean_d"] > 0 else "хуже"


def tickers_count(L: pd.DataFrame, h: int) -> dict:
    """Число бумаг из 17, у которых окно значимо лучше / хуже базового (DM по бумаге: лаг h − 1, HLN, двусторонний 5 %)."""
    better = worse = 0
    for _, g in L.sort_values("date").groupby("ticker"):
        v = verdict(dm_stat((g["b"] - g["a"]).to_numpy(float), h, h - 1))
        better, worse = better + (v == "лучше"), worse + (v == "хуже")
    return {"n_bumag_luchshe": int(better), "n_bumag_huzhe": int(worse), "n_bumag": int(L["ticker"].nunique())}


def dm_table(R: dict) -> pd.DataFrame:
    """OKNO_DM: каждое окно кроме базового × h × период (А, Б) × вариант (карточка, проект)."""
    rows = []
    for wid in MK.ids(R):
        if wid == S.BASE:
            continue
        for h in S.HORIZONS:
            for p in MK.PERIODS:
                L = pair_L(MK.frames(R[wid], h, p), MK.frames(R[S.BASE], h, p))
                cnt = tickers_count(L, h)
                pr, cd = project(L, h), card(L, h)
                x = dm_stat(d_card(L), h, pr["lag"])  # ряд карточки с лагом проекта: показывает, как значимость зависит от выбора лага
                cd |= {"dm_hln_lag_proekta": x["dm_hln"], "p2_lag_proekta": x["p2"]}
                for name, r in (("карточка", cd), ("проект", pr)):
                    rows.append({"okno": wid, "h": h, "period": p, "variant": name, **r, "p1_proekt": r.get("p1_proekt", NAN), "znachimo": verdict(r), **cnt})
    return pd.DataFrame(rows)
