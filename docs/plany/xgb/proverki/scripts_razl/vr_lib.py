"""Независимая библиотека проверяющего листа Р (разложение пути XGBoost h5).

Не импортирует `models_v2.gl3v.*`: QLIKE, окна, М17, D1, сбор ряда по зёрнам (среднее ПОТЕРЬ зёрен),
калибровка КЛ1, лестницы A и B написаны заново по определениям (common/m17.py, common/evalq.py, kal/pit.py).
Строки с датой прогноза > 31.12.2025 не материализуются (фильтр pyarrow при чтении + assert).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
LAST = pd.Timestamp("2025-12-31")
DEV_END = pd.Timestamp("2021-12-31")
FLT = [("date", "<=", LAST)]
H = 5
RG = ROOT / "data/regen/gl3v"
PRINT = ROOT / "moex_volatility/results/final/data/predictions_walkforward/xgboost_h5_annual.parquet"
PANEL = ROOT / "moex_volatility/data/features/features_all.parquet"
SEEDS = (42, 43, 44)

# узел -> список групп файлов по зёрнам (внутри группы файлы склеиваются по строкам)
NODES = {
    1: ("T2-FULL.r2", [[f"T2/T2-FULL.r2_h5_s{s}.parquet"] for s in SEEDS]),
    2: ("T2U.Kv.r2", [[f"U/T2U.Kv.r2_h5_s{s}.parquet"] for s in SEEDS]),
    3: ("T2S2.D1", [[f"U/T2S2/D1_h5_s{s}.parquet"] for s in SEEDS]),
    4: ("T2S5.K2", [[f"T2/T2S5.K2_h5_dev_s{s}.parquet", f"T2/T2S5.K2_h5_add_s{s}.parquet"] for s in SEEDS]),
    5: ("UPR8.XG5.I5", [[f"UPR8/UPR8.XG5.I5_dev_s{s}.parquet", f"UPR8/UPR8.XG5.I5_add_s{s}.parquet"] for s in SEEDS]),
    6: ("LAD.XG5.XL6.K0", [[f"LEST/XG5/LEST.XG5.XL6_dev_s{s}.parquet", f"LEST/XG5/LEST.XG5.XL6_add_s{s}.parquet"] for s in SEEDS]),
}


def rd(path, columns=None) -> pd.DataFrame:
    d = pd.read_parquet(path, filters=FLT, columns=columns)
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["date"] <= LAST].reset_index(drop=True)
    assert d["date"].max() <= LAST
    return d


def seed_frames(node: int) -> list:
    """Кадры (date, ticker, rv, f) по зёрнам узла; дубли ключей — assert."""
    if node == 0:
        d = rd(PRINT)
        return [d.rename(columns={"rv_actual": "rv", "rv_pred": "f"})[["date", "ticker", "rv", "f"]].astype({"rv": float, "f": float})]
    out = []
    for grp in NODES[node][1]:
        d = pd.concat([rd(RG / p) for p in grp], ignore_index=True)
        d = d.rename(columns={"y": "rv", "F": "f"})[["date", "ticker", "rv", "f"]].astype({"rv": float, "f": float})
        assert not d.duplicated(["date", "ticker"]).any(), "дубли ключей в склейке dev+add"
        out.append(d)
    return out


def tp_panel() -> pd.DataFrame:
    """t⁺ = дата H-й следующей строки бумаги в панели (по строкам панели диссертации); строки панели ≥ 2026 не читаются -> NaT (= позже 2025)."""
    P = rd(PANEL, ["date", "ticker"]).sort_values(["ticker", "date"]).reset_index(drop=True)
    P["tp"] = P.groupby("ticker", sort=False)["date"].shift(-H)
    return P[["date", "ticker", "tp"]]


def qlike(rv, f):
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def kl1(fr: pd.DataFrame, tp: pd.DataFrame, min_pairs: int = 60) -> pd.DataFrame:
    """КЛ1: f·exp(s²/2); s² — выборочная дисперсия (ddof=1) ln(y/f) по ВСЕМ закрытым парам (t⁺ ≤ d), пул всех бумаг кадра; n < 60 → c = 1."""
    m = fr.merge(tp, on=["date", "ticker"], how="left", validate="one_to_one")
    ok = (m["rv"] > 0) & (m["f"] > 0) & m["tp"].notna()
    e = np.log(m.loc[ok, "rv"].to_numpy() / m.loc[ok, "f"].to_numpy())
    t = m.loc[ok, "tp"].to_numpy("datetime64[ns]")
    o = np.argsort(t, kind="stable")
    c1 = np.concatenate([[0.0], np.cumsum(e[o])])
    c2 = np.concatenate([[0.0], np.cumsum(e[o] ** 2)])
    n = np.searchsorted(t[o], m["date"].to_numpy("datetime64[ns]"), side="right")
    nn = np.maximum(n, 2).astype(float)
    var = np.maximum((c2[n] - c1[n] ** 2 / nn) / (nn - 1.0), 0.0)
    c = np.where(n >= min_pairs, np.exp(var / 2.0), 1.0)
    out = fr.copy()
    out["f"] = fr["f"].to_numpy() * c
    return out


def kl1_brute(fr: pd.DataFrame, tp: pd.DataFrame, dates) -> dict:
    """Перебор «в лоб» (np.var на срезе) на выбранных датах — для сверки kl1()."""
    m = fr.merge(tp, on=["date", "ticker"], how="left")
    m = m[(m["rv"] > 0) & (m["f"] > 0) & m["tp"].notna()]
    e_all = np.log(m["rv"] / m["f"])
    res = {}
    for d in dates:
        e = e_all[m["tp"] <= d].to_numpy()
        res[d] = float(np.exp(np.var(e, ddof=1) / 2.0)) if len(e) >= 60 else 1.0
    return res


def loss_table(frames_by_name: dict) -> pd.DataFrame:
    """frames_by_name: имя -> список кадров зёрен. Общие ключи (rv > 0 у ВСЕХ кадров); потеря ряда = среднее потерь по зёрнам."""
    idx = None
    for fl in frames_by_name.values():
        for d in fl:
            k = pd.MultiIndex.from_frame(d.loc[d["rv"] > 0, ["date", "ticker"]])
            idx = k if idx is None else idx.intersection(k)
    base, cols = None, {}
    for name, fl in frames_by_name.items():
        ls = []
        for d in fl:
            x = d.set_index(["date", "ticker"]).loc[idx].sort_index()
            assert np.isfinite(x["f"]).all() and (x["f"] > 0).all()
            if base is None:
                base = x[["rv"]].copy()
            else:
                assert np.allclose(x["rv"].to_numpy(), base["rv"].to_numpy(), rtol=1e-9, atol=0), "факт rv разный"
            ls.append(qlike(x["rv"].to_numpy(), x["f"].to_numpy()))
        cols[name] = np.mean(np.vstack(ls), axis=0)
    L = base.reset_index()
    L["year"] = L["date"].dt.year
    for k, v in cols.items():
        L[k] = v
    return L


def window(L: pd.DataFrame, tp: pd.DataFrame, w: str) -> pd.DataFrame:
    L = L.merge(tp, on=["date", "ticker"], how="left")
    if w == "full":
        return L[L["year"].between(2017, 2025)]
    if w == "strict":
        return L[L["year"].between(2017, 2025) & L["tp"].notna() & (L["tp"] <= LAST)]
    if w == "dev":
        return L[L["year"].between(2017, 2021) & L["tp"].notna() & (L["tp"] <= DEV_END)]
    if w == "2022-25":
        return L[L["year"].between(2022, 2025)]
    raise ValueError(w)


def m17(Lw: pd.DataFrame, name: str) -> float:
    q = Lw.groupby("ticker")[name].mean()
    assert len(q) == 17
    return float(q.mean())


def d1(Lw: pd.DataFrame, name: str) -> float:
    return float(Lw.groupby("year")[name].mean().mean())


def ladder(vals: list, labels: list) -> list:
    """vals — М17 последовательных узлов; вклады, доли от полного пути; сумма вкладов = путь."""
    steps = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    total = vals[-1] - vals[0]
    assert abs(sum(steps) - total) < 1e-12
    return [(labels[i], labels[i + 1], vals[i], vals[i + 1], steps[i], 100.0 * steps[i] / total) for i in range(len(steps))]
