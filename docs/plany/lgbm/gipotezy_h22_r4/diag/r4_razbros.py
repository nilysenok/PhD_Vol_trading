"""Q5 (д): надбавка по прогнозной неопределённости над ENS. Только dev, PIT.

u строки — разброс прогнозов дня d (цель не участвует): sd ln шести членов-зёрен (NOES 42–44, MON 42–44); |ln F3 − ln MON|; sd ln трёх зёрен NOES;
рыночная u (среднее по бумагам даты). z = (u − m_d) / s_d, m_d и s_d — по строкам с датой ≤ d (расширяющееся окно, только прогнозы).
F' = ENS · exp(a · z), a — PIT по закрытым парам из сетки GA (0 — без изменения). Контроль — u, циклически сдвинутая на 252 строки внутри бумаги.
Отдельно — арифметическое среднее членов вместо геометрического под всеми слоями (AM ≥ GM: надбавка ≈ ½ разброса).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import r4_lib as R
from models_v2.gl3v.lgbm_h22a import layers as Ly

GA = (0.0, -0.05, -0.025, 0.025, 0.05, 0.1, 0.15, 0.2)


def zscore(K, u: np.ndarray) -> np.ndarray:
    """z по расширяющимся средним и sd u по строкам с датой ≤ d."""
    d = pd.Series(u).groupby(K.D["date"].to_numpy())
    s1, s2, n = d.sum().cumsum(), (pd.Series(u) ** 2).groupby(K.D["date"].to_numpy()).sum().cumsum(), d.size().cumsum()
    m = (s1 / n).reindex(K.D["date"]).to_numpy()
    sd = np.sqrt(np.maximum((s2 / n).reindex(K.D["date"]).to_numpy() - m ** 2, 1e-18))
    return (u - m) / sd


def u_all(K, D, seeds_cols) -> np.ndarray:
    return np.std(np.column_stack([np.log(D[c].to_numpy()) for c in seeds_cols]), axis=1, ddof=1)


def addon(K, base: np.ndarray, z: np.ndarray) -> tuple:
    a = Ly.pit(K.e.pr, lambda v: base * np.exp(v * z), GA)
    return base * np.exp(a * z), a


def market(K, u: np.ndarray) -> np.ndarray:
    return pd.Series(u).groupby(K.D["date"].to_numpy()).transform("mean").to_numpy()


def build(K) -> list:
    D, rows = K.D, []
    six = [f"n{s}" for s in R.SEEDS] + [f"m{s}" for s in R.SEEDS]
    us = {"sd ln шести членов-зёрен (NOES, MON)": u_all(K, D, six),
          "|ln F3 − ln MON|": np.abs(np.log(D["f3"].to_numpy()) - np.log(D["mon"].to_numpy())),
          "sd ln трёх зёрен NOES": u_all(K, D, [f"n{s}" for s in R.SEEDS])}
    us["рыночная u (среднее sd шести по дате)"] = market(K, us["sd ln шести членов-зёрен (NOES, MON)"])
    for nm, u in us.items():
        z = zscore(K, u)
        f, a = addon(K, K.ens, z)
        seeds = {s: addon(K, K.ens_s[s], z)[0] for s in R.SEEDS}
        ctrl = addon(K, K.ens, zscore(K, K.roll_t(u)))[0]
        rows.append(K.row("Q5", f"ENS · exp(a·z), z — {nm}", f, "PIT", seeds=seeds, ctrl=ctrl,
                          note=f"a по годам {R.by_year(a, K.yr)}; corr(u, |ln RV/ENS|) {float(np.corrcoef(u, np.abs(np.log(K.rv / K.ens)))[0, 1]):.3f}"))
    am6 = np.mean(np.column_stack([D[c].to_numpy() for c in six]), axis=1)
    f = K.pipe(am6)
    seeds = {s: K.pipe(0.5 * (D[f"n{s}"].to_numpy() + D[f"m{s}"].to_numpy())) for s in R.SEEDS}
    rows.append(K.row("Q5", "арифм. среднее шести членов-зёрен → все слои (вместо геом.)", f, "PIT слоёв", seeds=seeds,
                      ctrl=K.pipe(K.pre * np.exp(np.mean(np.log(am6 / K.pre)))),
                      note=f"ln(AM/GM) среднее {float(np.mean(np.log(am6 / K.pre))):.4f}; зёрна — арифм. среднее NOES s и MON s; контроль — ENS-pre с постоянной надбавкой того же среднего (оракул уровня)"))
    am2 = 0.5 * (D["f3"].to_numpy() + D["mon"].to_numpy())
    rows.append(K.row("Q5", "арифм. среднее F3 и MON → все слои", K.pipe(am2), "PIT слоёв", seeds=seeds,
                      ctrl=K.pipe(K.pre * np.exp(np.mean(np.log(am2 / K.pre)))), note=f"ln(AM/GM) среднее {float(np.mean(np.log(am2 / K.pre))):.4f}"))
    return rows
