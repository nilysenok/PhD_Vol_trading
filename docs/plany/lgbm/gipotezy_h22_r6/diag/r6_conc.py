"""Концентрация потери ENS.K по строкам (п. 1 задания В11-H22R6) и что известно заранее в худших строках (п. 2). Только описание; эффектов гипотез здесь нет.

Вклад строки — q_i / (17 · n_бумаги) (сумма = М17). Признаки на t⁺ (RV, n_bars, рыночный всплеск, перерыв в торгах) — только описание; признаки на d — то, что известно заранее.
Эталон «логнормальный шум»: e = ln(RV/F) ~ N(μ_бумаги, σ²_бумаги) с теми же μ, σ, что у ENS.K, зерно 0 — сколько концентрации даёт сама форма QLIKE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from r6_lib import K, ql, TICKERS

TOPS = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
LN2 = float(np.log(2.0))


def flags(k: K) -> dict:
    """Булевы признаки строк (описание худших строк)."""
    D, X = k.D, k.e.X
    r = k.rv / k.ens
    xd = X.index[X["n"] >= 12]
    tp = k.tp
    pos = xd.searchsorted(tp)
    prev = pd.DatetimeIndex(np.where(pos > 0, xd[np.maximum(pos - 1, 0)], pd.NaT))
    nxt = pd.DatetimeIndex(np.where(pos + 1 < len(xd), xd[np.minimum(pos + 1, len(xd) - 1)], pd.NaT))
    gb, ga = (tp - prev).days.to_numpy(), (nxt - tp).days.to_numpy()
    nb_t, med_nb = k.pt_["n_bars"].to_numpy(float), k.pt_["med_nb252"].to_numpy(float)
    q01 = k.pd_["q01_rv"].to_numpy(float)  # 1-й процентиль RV бумаги за 504 дня до d (известен на d)
    mdev = k.mkt_dev_t
    dmon = D["date"].dt.month.to_numpy()
    return {
        "недопрогноз (RV > F)": r > 1,
        "перепрогноз (RV < F)": r < 1,
        "всплеск RV/F > 5": r > 5,
        "RV/F < 0,2": r < 0.2,
        "стык лет (d — декабрь, t⁺ — январь)": (dmon == 12) & (tp.year.to_numpy() > D["date"].dt.year.to_numpy()),
        "t⁺ — сессии 1…5 нового года (jn по календарю на d)": (k.jn >= 1) & (k.jn <= 5),
        "t⁺ — сессии 6…22 нового года": k.jn >= 6,
        "стык лет, дата цели на d неизвестна (слой календаря выключен)": (k.jn >= 1) & ~k.t_known,
        "t⁺ — суббота": tp.dayofweek.to_numpy() >= 5,
        "t⁺ после перерыва ≥ 4 дней": gb >= 4,
        "t⁺ перед перерывом ≥ 4 дней": ga >= 4,
        "t⁺ между выходными (перерыв ≥ 3 до и после)": (gb >= 3) & (ga >= 3),
        "тонкая сессия t⁺ (n_bars < ½ медианы бумаги)": nb_t < 0.5 * med_nb,
        "RV(t⁺) ниже 1-го процентиля бумаги за 504 дня": k.rv < q01,
        "рыночный всплеск на t⁺ (рынок > 2 × среднего 22 дней)": mdev > LN2,
        "одиночный всплеск (RV/F > 5, рынок < 1,5 ×)": (r > 5) & (mdev < np.log(1.5)),
        "t⁺ в 2020-02…04": ~k.mask_spike,
        "d в 2020 году": ~k.mask_2020,
    }


def concentration(k: K, f: np.ndarray, rv: np.ndarray | None = None, mask=None) -> dict:
    c = k.contrib(f) if rv is None else _contrib_rv(k, rv, f)
    if mask is not None:
        c = c[mask]
    s = np.sort(c)[::-1]
    tot = s.sum()
    return {f"top_{t:g}%": float(s[: max(1, int(round(len(s) * t / 100)))].sum() / tot) for t in TOPS} | {"строк": len(s), "М17_сумма": float(tot)}


def _contrib_rv(k: K, rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = pd.Series(k.tk).map(pd.Series(k.tk).value_counts()).to_numpy(float)
    return ql(rv, f) / (len(TICKERS) * n)


def lognormal_rv(k: K, seed: int = 0) -> np.ndarray:
    e = np.log(k.rv / k.ens)
    s = pd.Series(e).groupby(k.tk)
    mu, sd = s.transform("mean").to_numpy(), s.transform("std").to_numpy()
    return k.ens * np.exp(mu + sd * np.random.default_rng(seed).standard_normal(len(e)))


def tables(k: K) -> dict:
    out = {}
    rows = [{"ряд": "ENS.K, все строки"} | concentration(k, k.ens),
            {"ряд": "ENS.K, без d 2020 года"} | concentration(k, k.ens, mask=k.mask_2020),
            {"ряд": "эталон: логнормальный шум с μ, σ бумаги ENS.K (зерно 0)"} | concentration(k, k.ens, rv=lognormal_rv(k, 0)),
            {"ряд": "эталон: то же, зерно 1"} | concentration(k, k.ens, rv=lognormal_rv(k, 1))]
    for y in range(2017, 2022):
        rows.append({"ряд": f"ENS.K, d в {y}"} | concentration(k, k.ens, mask=k.yr == y))
    out["C1_konc.csv"] = pd.DataFrame(rows)

    c = k.contrib(k.ens)
    order = np.argsort(-c, kind="stable")
    F = flags(k)
    rows = []
    for t in (0.5, 1.0, 2.0, 5.0, 100.0):
        top = order[: max(1, int(round(len(c) * t / 100)))]
        r = {"срез": f"{t:g}% худших" if t < 100 else "все строки", "строк": len(top), "доля_М17": float(c[top].sum() / c.sum())}
        for name, m in F.items():
            r[f"{name}: строк"] = int(m[top].sum())
            r[f"{name}: доля М17"] = float(c[top][m[top]].sum() / c.sum())
        rows.append(r)
    out["C2_sostav.csv"] = pd.DataFrame(rows).set_index("срез").T.reset_index().rename(columns={"index": "признак"})

    top = order[: int(round(len(c) * 0.005))]
    D = k.D
    L = pd.DataFrame({"ранг": np.arange(1, len(top) + 1), "d": D["date"].to_numpy()[top], "t+": k.tp[top], "бумага": k.tk[top],
                      "RV": k.rv[top], "F": k.ens[top], "RV/F": k.rv[top] / k.ens[top], "QLIKE": ql(k.rv[top], k.ens[top]),
                      "доля_М17_%": 100 * c[top] / c.sum(), "рынок_dev_t+": k.mkt_dev_t[top],
                      "n_bars_t+/медиана": k.pt_["n_bars"].to_numpy(float)[top] / k.pt_["med_nb252"].to_numpy(float)[top],
                      "jump_t+/RV": k.pt_["jump"].to_numpy(float)[top] / k.rv[top],
                      "RV5_d/F": k.pd_["rv5"].to_numpy(float)[top] / k.ens[top], "mx22_d/F": k.pd_["mx22"].to_numpy(float)[top] / k.ens[top],
                      "jn": k.jn[top], "дата_цели_на_d_известна": k.t_known[top]})
    out["C3_hudshie_0.5.csv"] = L

    # по t⁺: какие даты цели несут худшие 1 %
    top1 = order[: int(round(len(c) * 0.01))]
    T = pd.DataFrame({"t+": k.tp[top1], "c": c[top1], "b": k.tk[top1]})
    g = T.groupby("t+").agg(строк=("c", "size"), доля_М17=("c", "sum"), бумаги=("b", lambda s: " ".join(sorted(s))))
    g["доля_М17"] /= c.sum()
    g["рынок_dev_t+"] = k.e.X["dev"].reindex(g.index).to_numpy()
    out["C3b_daty_tseli_1.csv"] = g.sort_values("доля_М17", ascending=False).reset_index()

    # тип даты цели (на всех строках): средняя ошибка e = ln(RV/F), доля потери против доли строк — по годам
    e = np.log(k.rv / k.ens)
    q = ql(k.rv, k.ens)
    typ = np.full(len(e), "прочие", dtype=object)
    typ[(k.jn >= 6)] = "новый год, сессии 6…22"
    typ[(k.jn >= 2) & (k.jn <= 5)] = "новый год, сессии 2…5"
    typ[k.jn == 1] = "новый год, сессия 1"
    tb = np.asarray(flags(k)["t⁺ после перерыва ≥ 4 дней"]) & (k.jn == 0)
    typ[tb] = "после перерыва ≥ 4 дней (не январь)"
    typ[(k.tp.dayofweek.to_numpy() >= 5)] = "суббота"
    ta = np.asarray(flags(k)["t⁺ перед перерывом ≥ 4 дней"]) & (typ == "прочие")
    typ[ta] = "перед перерывом ≥ 4 дней"
    rows = []
    for t in sorted(set(typ)):
        m = typ == t
        r = {"тип t⁺": t, "строк": int(m.sum()), "доля_строк": float(m.mean()), "доля_М17": float(c[m].sum() / c.sum()), "ср_QLIKE": float(q[m].mean()), "ср_e": float(e[m].mean())}
        for y in range(2017, 2022):
            my = m & (k.yr == y)
            r[f"ср_e_{y}"] = float(e[my].mean()) if my.any() else np.nan
            r[f"ср_e_минус_года_{y}"] = float(e[my].mean() - e[k.yr == y].mean()) if my.any() else np.nan
        r["ср_e_без_2020"] = float(e[m & k.mask_2020].mean())
        rows.append(r)
    out["C4_tip_daty.csv"] = pd.DataFrame(rows)

    # нижняя сторона: перепрогноз при малой RV; положение F относительно минимума и уровня бумаги (на d)
    r = k.rv / k.ens
    mn = k.pd_["min_rv252"].to_numpy(float)
    g504 = np.exp(k.pd_["g504"].to_numpy(float))
    rv5 = k.pd_["rv5"].to_numpy(float)
    rows = []
    bins = [(0, 0.1), (0.1, 0.2), (0.2, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 10), (10, np.inf)]
    for lo, hi in bins:
        m = (r >= lo) & (r < hi)
        rows.append({"группа": f"RV/F в [{lo:g}; {hi:g})", "строк": int(m.sum()), "доля_строк": float(m.mean()), "доля_М17": float(c[m].sum() / c.sum()),
                     "ср_QLIKE": float(q[m].mean()) if m.any() else np.nan})
    for name, m in {"F < минимум RV бумаги за 252 дня до d": k.ens < mn, "F < 2 × минимума": k.ens < 2 * mn,
                    "F < g504 (геом. уровень 504)": k.ens < g504, "F > 3 × RV5 на d": k.ens > 3 * rv5, "F < ⅓ × RV5 на d": k.ens < rv5 / 3,
                    "RV5 на d < ½ g504 (аномально тихо)": rv5 < 0.5 * g504}.items():
        rows.append({"группа": name, "строк": int(m.sum()), "доля_строк": float(m.mean()), "доля_М17": float(c[m].sum() / c.sum()),
                     "ср_QLIKE": float(q[m].mean()) if m.any() else np.nan, "ср_e": float(e[m].mean()) if m.any() else np.nan})
    out["C5_niz.csv"] = pd.DataFrame(rows)

    # RV в тонкие дни: как RV(t⁺) связана с n_bars(t⁺); минимальные RV
    nbr = k.pt_["n_bars"].to_numpy(float) / k.pt_["med_nb252"].to_numpy(float)
    rows = []
    for lo, hi in [(0, 0.25), (0.25, 0.5), (0.5, 0.8), (0.8, 1.2), (1.2, np.inf)]:
        m = (nbr >= lo) & (nbr < hi)
        rows.append({"n_bars(t⁺)/медиана": f"[{lo:g}; {hi:g})", "строк": int(m.sum()), "доля_М17": float(c[m].sum() / c.sum()) if m.any() else 0.0,
                     "ср_e": float(e[m].mean()) if m.any() else np.nan, "ср_QLIKE": float(q[m].mean()) if m.any() else np.nan,
                     "доля_RV/F<0,2": float((r[m] < 0.2).mean()) if m.any() else np.nan})
    m = np.isnan(nbr)
    rows.append({"n_bars(t⁺)/медиана": "медиана не определена", "строк": int(m.sum()), "доля_М17": float(c[m].sum() / c.sum()) if m.any() else 0.0})
    out["C6_tonkie.csv"] = pd.DataFrame(rows)
    return out
