"""Признаки строки, известные на день d (для слоёв H22-32…), и описательные признаки дня t⁺ (только для разбора). Файлов не читает: панель — `K.P` (≤ 31.12.2021).

На d: доля скачковой части в RV бумаги за 22 и 252 сессии (jump / RV, по дням ≤ d); max RV за 22 сессии к F; RV 5 к F; рыночный режим s5 − L504;
частота всплесков RV/F > 5 у бумаги по закрытым парам ENS.K (t⁺ ≤ d); перерыв перед t⁺ по календарю на d (дней); номер сессии нового года jn.
На t⁺ (описание): доля jump в RV дня t⁺ — «ночной разрыв цены» при ≥ 0,8 (причина не классифицируется: дивидендные данные не используются).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from r6_lib import K, ql


def panel_extra(k: K) -> tuple:
    """(на d, на t⁺): jsh22, jsh252 — Σ jump / Σ RV бумаги за 22 / 252 сессии по день включительно."""
    P = k.P.sort_values(["ticker", "date"]).copy()
    g = P.groupby("ticker")
    sj22, sr22 = g["jump"].transform(lambda s: s.rolling(22).sum()), g["rv"].transform(lambda s: s.rolling(22).sum())
    sj252 = g["jump"].transform(lambda s: s.rolling(252, min_periods=60).sum())
    sr252 = g["rv"].transform(lambda s: s.rolling(252, min_periods=60).sum())
    P["jsh22"], P["jsh252"], P["jsh1"] = sj22 / sr22, sj252 / sr252, P["jump"] / P["rv"].where(P["rv"] > 0)
    Pi = P.set_index(["date", "ticker"])
    at_d = pd.MultiIndex.from_frame(k.D[["date", "ticker"]])
    at_t = pd.MultiIndex.from_arrays([k.D["tp"], k.D["ticker"]])
    return Pi.reindex(at_d), Pi.reindex(at_t)


def feats(k: K) -> dict:
    if getattr(k, "_feats", None) is not None:
        return k._feats
    pdx, ptx = panel_extra(k)
    X = k.e.X
    du = pd.DatetimeIndex(k.e.dates_u)
    reg = (X["s5"] - X["L504"]).reindex(du).to_numpy()[k.codes]
    r = k.rv / k.ens
    spk = k.gsum((r > 5).astype(float)) / np.maximum(k.n_t, 1)
    spk_pool = k.psum((r > 5).astype(float)) / np.maximum(k.n_p, 1)
    k._feats = {
        "jsh22": pdx["jsh22"].to_numpy(float), "jsh252": pdx["jsh252"].to_numpy(float),
        "mx22F": k.pd_["mx22"].to_numpy(float) / k.ens, "rv5F": k.pd_["rv5"].to_numpy(float) / k.ens,
        "reg": reg, "spk_t": np.where(k.n_t >= 60, spk, np.nan), "spk_pool": spk_pool,
        "gap_b": k.gap_b, "jn": k.jn,
        "quiet": k.pd_["rv5"].to_numpy(float) < 0.5 * np.exp(k.pd_["g504"].to_numpy(float)),
        "night_t": ptx["jsh1"].to_numpy(float) >= 0.8,  # описание t⁺
    }
    return k._feats


def known_table(k: K) -> pd.DataFrame:
    """C7: по корзинам признаков на d — строк, доля М17, среднее RV/F (QLIKE-оптимальный множитель группы), P(RV/F > 5), средняя ошибка e; то же без 2020 года."""
    F = feats(k)
    c = k.contrib(k.ens)
    r = k.rv / k.ens
    e = np.log(r)
    spec = {
        "jsh22 на d": (F["jsh22"], [0, 0.1, 0.2, 0.3, 0.5, 1.01]),
        "jsh252 на d": (F["jsh252"], [0, 0.1, 0.15, 0.2, 0.3, 1.01]),
        "max RV 22 / F на d": (F["mx22F"], [0, 1, 2, 4, 8, np.inf]),
        "RV5 / F на d": (F["rv5F"], [0, 0.5, 1, 2, 4, np.inf]),
        "рынок s5 − L504 на d": (F["reg"], [-np.inf, -0.3, 0, 0.3, np.log(2), np.inf]),
        "частота RV/F > 5 бумаги (закрытые пары)": (F["spk_t"], [0, 0.01, 0.02, 0.03, 0.05, 1.01]),
        "перерыв перед t⁺, дней (календарь на d)": (F["gap_b"], [0, 1.5, 3.5, 5.5, 30]),
        "ночной разрыв на t⁺ (jump/RV ≥ 0,8) — описание": (F["night_t"].astype(float), [-0.5, 0.5, 1.5]),
    }
    rows = []
    for name, (v, b) in spec.items():
        cut = pd.cut(v, b, right=False)
        for iv in cut.categories:
            m = np.asarray(cut == iv)
            if not m.any():
                continue
            m2 = m & k.mask_2020
            rows.append({"признак": name, "корзина": str(iv), "строк": int(m.sum()), "доля_строк": float(m.mean()), "доля_М17": float(c[m].sum() / c.sum()),
                         "ср_RV/F": float(r[m].mean()), "P(RV/F>5)": float((r[m] > 5).mean()), "ср_e": float(e[m].mean()), "ср_QLIKE": float(ql(k.rv[m], k.ens[m]).mean()),
                         "ср_RV/F_без_2020": float(r[m2].mean()) if m2.any() else np.nan, "P(RV/F>5)_без_2020": float((r[m2] > 5).mean()) if m2.any() else np.nan})
        m = np.isnan(v)
        if m.any():
            rows.append({"признак": name, "корзина": "не определено", "строк": int(m.sum()), "доля_строк": float(m.mean()), "доля_М17": float(c[m].sum() / c.sum()),
                         "ср_RV/F": float(r[m].mean()), "P(RV/F>5)": float((r[m] > 5).mean()), "ср_e": float(e[m].mean()), "ср_QLIKE": float(ql(k.rv[m], k.ens[m]).mean())})
    return pd.DataFrame(rows)


def night_share(k: K) -> pd.DataFrame:
    """C8: доля потери на строках с ночным разрывом на t⁺ по срезам худших строк (описание)."""
    F = feats(k)
    c = k.contrib(k.ens)
    o = np.argsort(-c, kind="stable")
    rows = []
    for t in (0.5, 1.0, 2.0, 5.0, 100.0):
        top = o[: max(1, int(round(len(c) * t / 100)))]
        m = F["night_t"][top]
        mk = k.mkt_dev_t[top] > np.log(2)
        rows.append({"срез": f"{t:g}%", "строк": len(top), "ночной разрыв: строк": int(m.sum()), "ночной разрыв: доля М17": float(c[top][m].sum() / c.sum()),
                     "ночной разрыв без рыночного всплеска: строк": int((m & ~mk).sum()), "ночной разрыв без рыночного всплеска: доля М17": float(c[top][m & ~mk].sum() / c.sum())})
    return pd.DataFrame(rows)
