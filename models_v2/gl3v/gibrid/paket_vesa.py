"""Пакет Z11: веса во времени — веса правил P2, P3, P2с по месяцам, множители сессий выходного дня по месяцам, эффективный вес каждой компоненты в ансамбле Э+ по годам.

Эффективный вес компоненты j в строке — среднее по десяти правилам ансамбля (A2, P1, P2×4, P4×2, P3, P2с) эластичности ln F_правила по ln x_j: у правил в логарифмах это вес w_j,
у правил в уровнях — w_j·x_j / Σ w·x (доля компоненты в самом прогнозе; у P3 сумма весов не 1, эластичности — 1). Ансамбль — геометрическое среднее, поэтому сумма по j равна 1 в каждой строке.
Строки месяцев до накопления `MIN_ISTORIYA` известных дат — P1 (равные веса в логарифмах), как в `Pul.prognoz`. Прогнозы правил, собранные из этих весов, сверяются с Э+ (`proverka`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pravila_p as PP, pravila_p3 as P3
from .smes import MIN_ISTORIYA

NAZVANIYA_YACHEEK = {1: "(1,0) дата — выходная", 2: "(0,1) цель — выходная", 3: "(1,1) обе"}


def _w_mes(pul: PP.Pul, w_mes: dict) -> np.ndarray:
    """Веса месяца каждой строки: (n, K); строка берёт веса месяца своей даты (как `Pul.prognoz`)."""
    R = pul.R
    return np.stack([w_mes[int(j0)] for j0 in R.m0])[R.dj]


def _eps_uroven(W, X):
    z = W * X
    return z / z.sum(axis=1, keepdims=True)


def pravila_eps(pul: PP.Pul, vesa_pravil: dict, v3: dict, v2s: dict) -> tuple:
    """(F, eps): прогнозы десяти правил (n, 10) и эластичности по компонентам (10, n, K) в порядке IMENA + P3 + P2с."""
    R, X, LX, K = pul.R, pul.X, pul.LX, len(pul.cols)
    rano = R.nk[R.m0[R.dj]] < MIN_ISTORIYA
    ravn, geo = np.full((len(X), K), 1.0 / K), np.exp(LX.mean(axis=1))
    baza = np.zeros(K)
    baza[[pul.cols.index(b) for b in PP.BAZA]] = 1.0 / len(PP.BAZA)
    F, E = [np.exp(R.LF.mean(axis=1)), geo], [np.tile(baza, (len(X), 1)), ravn]
    for p in PP.IMENA[2:]:
        W, log = _w_mes(pul, vesa_pravil[p]), p.endswith("log") or p.startswith("P4")
        f = np.exp(np.einsum("ij,ij->i", W, LX)) if log else np.einsum("ij,ij->i", W, X)
        F.append(np.where(rano, geo, f))
        E.append(np.where(rano[:, None], ravn, W if log else _eps_uroven(W, X)))
    W3 = _w_mes(pul, v3)
    j0r = R.m0[R.dj]
    W2 = np.stack([v2s[int(j)][t] for j, t in zip(j0r, R.ti)])
    for W in (W3, W2):
        F.append(np.where(rano, geo, np.einsum("ij,ij->i", W, X)))
        E.append(np.where(rano[:, None], ravn, _eps_uroven(W, X)))
    return np.column_stack(F), np.stack(E)


def effektivnye(pul: PP.Pul, vesa_pravil: dict, v3: dict, v2s: dict, eplus) -> pd.DataFrame:
    """Эффективные веса компонент по годам даты прогноза: среднее по строкам года; сверка: ln Э+ = среднее ln прогнозов десяти правил (отн. 1e-9), сумма весов строки = 1."""
    F, E = pravila_eps(pul, vesa_pravil, v3, v2s)
    if np.abs(np.exp(np.log(F).mean(axis=1)) / np.asarray(eplus) - 1).max() > 1e-9:
        raise ValueError("правила, собранные из весов, не воспроизводят Э+")
    eps = E.mean(axis=0)
    if np.abs(eps.sum(axis=1) - 1).max() > 1e-9:
        raise ValueError("эффективные веса строки не суммируются в 1")
    god = pd.DatetimeIndex(pul.df["date"]).year.to_numpy()
    out = pd.DataFrame(eps, columns=pul.cols).assign(god=god)
    g = out.groupby("god")
    return g.mean().stack().rename("znachenie").reset_index().rename(columns={"level_1": "komponenta"}).merge(g.size().rename("n").reset_index(), on="god")


def vesa_mesyacy(pul: PP.Pul, vesa_pravil: dict, v3: dict, v2s: dict) -> pd.DataFrame:
    """Веса правил P2 (расширяющееся окно, уровни), P3 и P2с (среднее по бумагам) по первым дням месяцев: месяц × правило × компонента; n — известных дат на дату пересмотра."""
    R, rows = pul.R, []
    for j0 in sorted(int(x) for x in pul.nach):
        mes, n = str(R.D[j0])[:7], int(R.nk[j0])
        for imya, w in (("P2", vesa_pravil["P2_Wexp_ur"][j0]), ("P3", v3[j0]), ("P2s", np.asarray(v2s[j0]).mean(axis=0))):
            rows += [dict(klyuch=mes, imya=imya, komponenta=c, znachenie=float(x), n=n) for c, x in zip(pul.cols, w)]
    return pd.DataFrame(rows)


def mnozhiteli_mesyacy(date, kod, m, m_ob) -> pd.DataFrame:
    """Множители сессий выходного дня по месяцам: средний множитель бумаги и общий множитель ячейки (1 — (1,0), 2 — (0,1), 3 — (1,1)); только строки в ячейках."""
    d = pd.DataFrame(dict(klyuch=pd.DatetimeIndex(date).strftime("%Y-%m"), kod=np.asarray(kod), m=np.asarray(m, float), m_ob=np.asarray(m_ob, float)))
    d = d[d["kod"] > 0]
    g = d.groupby(["klyuch", "kod"]).agg(m_bumagi=("m", "mean"), m_obshchij=("m_ob", "mean"), n=("m", "size")).reset_index()
    g["imya"] = g["kod"].map(NAZVANIYA_YACHEEK)
    return g.melt(id_vars=["klyuch", "imya", "n"], value_vars=["m_bumagi", "m_obshchij"], var_name="komponenta", value_name="znachenie")[["klyuch", "imya", "komponenta", "znachenie", "n"]]


def mnozhiteli_v4_mesyacy(date, kod, kolonki: dict) -> pd.DataFrame:
    """Те же месяцы × ячейки для цепочки с В4: среднее по строкам ячейки каждого ряда из `kolonki` (имя → значения строки: множитель В4, множитель В2, априор); только строки в ячейках (`kod` > 0)."""
    d = pd.DataFrame(dict(klyuch=pd.DatetimeIndex(date).strftime("%Y-%m"), kod=np.asarray(kod)) | {k: np.asarray(v, float) for k, v in kolonki.items()})
    g = d[d["kod"] > 0].groupby(["klyuch", "kod"]).agg(n=("kod", "size"), **{k: (k, "mean") for k in kolonki}).reset_index()
    g["imya"] = g["kod"].map(NAZVANIYA_YACHEEK)
    return g.melt(id_vars=["klyuch", "imya", "n"], value_vars=list(kolonki), var_name="komponenta", value_name="znachenie")[["klyuch", "imya", "komponenta", "znachenie", "n"]]
