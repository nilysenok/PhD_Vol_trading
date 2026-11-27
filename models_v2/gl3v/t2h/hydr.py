"""Р3-T2H, h = 22: почему результат XGBoost чувствителен к исключению HYDR. Только анализ сохранённых рядов; HYDR из выборки не исключается.

Окно — даты прогноза 2017–2025 (как М17 full), строки с rv > 0. Потеря строки — среднее QLIKE по зёрнам (толкование (9)).
Вклад группы g в сдвиг «М17 без HYDR − М17»: Δ_g = (среднее по 17 бумагам вклада c_ig − c_Hg)/16, где c_ig = Σ потерь бумаги в группе / n_i; ΣΔ_g = LOTO − М17.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, evalq
from models_v2.gl3v.common.m17_series import series

T = "HYDR"
YEARS = tuple(range(2017, 2026))
SHOCK_D = (pd.Timestamp("2022-01-01"), pd.Timestamp("2022-02-28"))  # даты прогноза, цели которых приходятся на февраль–апрель 2022 (остановка торгов 28.02–24.03)
SHOCK_LABEL = "даты прогноза янв.–фев. 2022"
_PAN: dict = {}


def panel(h: int) -> pd.DataFrame:
    if h not in _PAN:
        _PAN[h] = data.load("full")[["date", "ticker", f"tp{h}", "rv_m0"]].rename(columns={f"tp{h}": "tp"})
    return _PAN[h]


def rows(key: str, h: int) -> pd.DataFrame:
    """date, ticker, year, tp, rv, rv_m0, L (среднее потерь зёрен), e (среднее ln(rv/F)), lf (ln F среднее), c1 (множитель ех post к зерну 0 не нужен)."""
    s = next(x for x in series() if x.key == key)
    fr, _ = s.load(h)
    keep = ((fr[0]["rv"] > 0) & fr[0]["date"].dt.year.isin(YEARS)).to_numpy()
    base = fr[0][keep][["date", "ticker", "rv"]].reset_index(drop=True)
    L = np.zeros(len(base))
    e = np.zeros(len(base))
    for d in fr:
        d = d[keep].reset_index(drop=True)
        if not ((d["date"].values == base["date"].values).all() and (d["ticker"].values == base["ticker"].values).all()):
            raise ValueError(f"{key}: ключи зёрен не совпадают")
        r = d["rv"].to_numpy(float) / d["f"].to_numpy(float)
        L += (r - np.log(r) - 1) / len(fr)
        e += np.log(r) / len(fr)
    out = base.assign(L=L, e=e, year=base["date"].dt.year)
    return out.merge(panel(h), on=["date", "ticker"], how="left", validate="one_to_one")


def per_ticker(r: pd.DataFrame) -> pd.Series:
    return r.groupby("ticker")["L"].mean()


def loto(q: pd.Series, goal: float | None) -> dict:
    """М17, потеря HYDR, место HYDR (1 — наименьшая), М17 без каждой бумаги, число бумаг, исключение которых переводит цель."""
    s = float(q.sum())
    v = pd.Series({t: (s - x) / (len(q) - 1) for t, x in q.items()})
    out = {"m17": float(q.mean()), "hydr": float(q[T]), "rank": int(q.rank()[T]), "loto_hydr": float(v[T]),
           "loto_max": float(v.max()), "loto_max_t": str(v.idxmax()), "loto_min": float(v.min()), "loto_min_t": str(v.idxmin())}
    if goal is not None:
        out.update({"goal": goal, "margin": float(goal - q.mean()), "shift_hydr": float(v[T] - q.mean()),
                    "n_cross": int((v > goal).sum()), "cross": sorted(v.index[v > goal])})
    return out


def loto_values(q: pd.Series) -> pd.Series:
    """М17 без каждой бумаги."""
    return (q.sum() - q) / (len(q) - 1)


def decisions_h22() -> dict:
    """Решения цикла 1 по h = 22 (K-v: выигрыш финальной, %, p K-b) — из `decisions_h22.json`."""
    import json
    from models_v2.gl3v.upr import spec as S
    d = json.loads((S.R / "T2/decisions_h22.json").read_text())
    return {"kv_gain_pct": float(d["K-v"]["vs_prev"]["K-v"]["gain_pct"]), "kb_p": float(d["K-b"]["p"])}


def contrib(r: pd.DataFrame, g: pd.Series) -> pd.DataFrame:
    """Вклад групп в сдвиг LOTO(HYDR) − М17; столбцы: c_hydr, c_mean17, delta, share. Сумма delta = (М17 − Q_HYDR)/16."""
    n = r.groupby("ticker").size()
    c = (r.groupby(["ticker", g])["L"].sum().unstack(0) / n).fillna(0.0)
    d = (c.mean(axis=1) - c[T]) / (len(n) - 1)
    return pd.DataFrame({"c_hydr": c[T], "c_mean17": c.mean(axis=1), "delta": d, "share": d / d.sum()})


def window_group(r: pd.DataFrame) -> pd.Series:
    """Окно по дате прогноза: января–февраля 2022 (цели — остановка торгов), 2020, прочее 2022, остальное."""
    lab = pd.Series("прочие даты", index=r.index)
    lab[r["year"] == 2020] = "2020"
    lab[r["year"] == 2022] = "2022, кроме янв.–фев."
    lab[r["date"].between(*SHOCK_D)] = SHOCK_LABEL
    return lab


def shock(r: pd.DataFrame) -> pd.DataFrame:
    """Бумаги на датах SHOCK_D: сдвиг цели ln(rv_t+h/rv_m0), сдвиг прогноза ln(F/rv_m0) = сдвиг цели − e, ошибка e, потеря L."""
    x = r[r["date"].between(*SHOCK_D)].copy()
    x["tgt"] = np.log(x["rv"] / x["rv_m0"])
    x["fc"] = x["tgt"] - x["e"]
    return x.groupby("ticker")[["tgt", "fc", "e", "L"]].mean()


def level_shape(key: str, h: int) -> pd.DataFrame:
    """По бумаге: средняя ошибка e, ex post множитель c* = среднее rv/F (минимум QLIKE по c, оценён на всей выборке — потолок, не оценка),
    потеря с c* и доля «уровня» (L − L_c*)/L. Усреднено по зёрнам."""
    s = next(x for x in series() if x.key == key)
    fr, _ = s.load(h)
    acc = []
    for d in fr:
        d = d[(d["date"].dt.year.isin(YEARS)) & (d["rv"] > 0)]
        rr = d["rv"] / d["f"]
        c = rr.groupby(d["ticker"]).transform("mean")
        q = lambda x: (x - np.log(x) - 1)  # noqa: E731
        t = pd.DataFrame({"ticker": d["ticker"], "e": np.log(rr), "L": q(rr), "Ls": q(rr / c), "c": c})
        acc.append(t.groupby("ticker").mean())
    m = sum(acc) / len(acc)
    m["level_share"] = (m["L"] - m["Ls"]) / m["L"]
    return m


def models() -> list:
    return [("t2", "XGBoost T2 FULL", 1.100), ("T2U.Kv", "XGBoost простая T2U.Kv", 1.100), ("t1_final", "HAR-J FINAL", 0.900),
            ("t3", "LightGBM T3 FULL", 0.850), ("T3c3.F3", "LightGBM цикл 3 F3", 0.850)]


def trees() -> dict:
    """Число деревьев по шагам (год) и зёрнам у T2-FULL h22: из меты ряда."""
    import json
    from models_v2.gl3v.upr import spec as S
    m = json.loads((S.R / "T2/T2-FULL_h22_meta.json").read_text())
    return {int(y): [m["seeds"][s]["trees"][y] for s in ("42", "43", "44")] for y in m["seeds"]["42"]["trees"]}


def check_sum(r: pd.DataFrame) -> float:
    """Расхождение ΣΔ_g и LOTO − М17 (должно быть 0 до float)."""
    q = per_ticker(r)
    return float(contrib(r, r["year"])["delta"].sum() - (loto(q, None)["loto_hydr"] - q.mean()))


if __name__ == "__main__":
    r = rows("t2", 22)
    print(loto(per_ticker(r), 1.1), check_sum(r), evalq.qlike(1, 1))
