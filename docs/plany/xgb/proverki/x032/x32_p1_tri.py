"""X032-П п. 1 (часть 1): TRI_STROKI своим кодом. Опора без деревьев T28lxc62g_0 (форма версии; на h22 ещё T2v - «опора*»), версия из VYBOR_K11.csv, K14 - ряды HAR-J.
Числа М17 по окнам full А, full Б, без 2022, 2019, dev; шаги в % (опора к K14, версия к опоре); p - Ньюи-Уэст (лаг max(5, h-1), ядро Бартлетта, N(0,1)) по дневному ряду
d_t = сумма по строкам даты (потеря a - потеря b)/(17 * n бумаги). Сверка с zakrytie/TRI_STROKI.csv до 6 знаков (p - до 6 знаков, где ряд не вырожден).
Запуск: cd <копия>; OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/x032/x32_p1_tri.py"""
import math
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/x032")
import x32_lib as L  # noqa: E402

OPORA = "T28lxc62g_0"
WIN = ("full", "fullB", "bez2022", "2019", "dev")


def vybor() -> dict:
    return {int(r["h"]): r for r in L.read_semi(L.TIK + "/krug_11/VYBOR_K11.csv")}


def nw_p(d: np.ndarray, h: int) -> float:
    lag, T = max(5, h - 1), len(d)
    xc = d - d.mean()
    v = float(xc @ xc) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * float(xc[k:] @ xc[:-k]) / T
    if not v > 0:
        return float("nan")
    return float(2.0 * stats.norm.sf(abs(float(d.mean()) / math.sqrt(v / T))))


def frame(stage: str, form: str, h: int) -> pd.DataFrame:
    df = L.fill_targets(L.read_cells(stage, h), h)
    df["loss"] = L.loss_of(df, L.forecast(df, stage, h, form))
    return df


def loss_k14(h: int) -> pd.DataFrame:
    k = L.k14_rows(h)
    k["loss"] = L.loss_of(k, np.clip(k["f"].to_numpy(float), L.EPS, None))
    return k


def win_mask(df: pd.DataFrame, w: str) -> np.ndarray:
    Y = range(2017, 2026)
    if w == "full":
        return L.mask(df, Y)
    if w == "fullB":
        return L.mask(df, Y, "2025-12-31")
    if w == "bez2022":
        return L.mask(df, [y for y in Y if y != 2022])
    if w == "2019":
        return L.mask(df, [2019])
    return L.mask(df, range(2017, 2022), "2021-12-31")


def m17_of(df: pd.DataFrame, w: str) -> float:
    d = df[win_mask(df, w)]
    return float(d.groupby("ticker")["loss"].mean().mean())


def step(a: pd.DataFrame, b: pd.DataFrame, w: str, h: int) -> tuple:
    """(М17 a, % a к b, p_nw) на строках окна, общих для a и b (ключ ticker, date)."""
    m = a[win_mask(a, w)][["ticker", "date", "loss"]].merge(b[win_mask(b, w)][["ticker", "date", "loss"]], on=["ticker", "date"], suffixes=("_a", "_b"))
    n = m.groupby("ticker")["date"].transform("size")
    d = ((m["loss_a"] - m["loss_b"]) / (17 * n)).groupby(m["date"]).sum().sort_index().to_numpy()
    ma, mb = m.groupby("ticker")["loss_a"].mean().mean(), m.groupby("ticker")["loss_b"].mean().mean()
    return float(ma), 100.0 * (ma / mb - 1.0), nw_p(d, h), len(m)


def main() -> int:
    V = vybor()
    ref = L.read_semi(L.ZAK + "/TRI_STROKI.csv")
    got, bad, n_cmp, n_p = {}, 0, 0, 0
    for h in L.HS:
        ver_st, ver_fm = V[h]["stupen"], V[h]["forma"]
        k14, ver, op = loss_k14(h), frame(ver_st, ver_fm, h), frame(OPORA, ver_fm, h)
        series = {"K14": k14, "опора": op, "версия": ver}
        if h == 22:
            series["опора*"] = frame(OPORA, "T2v", h)
        for name, df in series.items():
            for w in WIN:
                got[("uroven", h, name, w)] = (m17_of(df, w), 100.0 * (m17_of(df, w) / m17_of(k14, w) - 1.0), None)
        for name, a, b in [("опора", op, k14), ("версия", ver, op)] + ([("опора*", series.get("опора*"), k14), ("версия", ver, series.get("опора*"))] if h == 22 else []):
            for w in ("full", "fullB", "bez2022", "2019"):
                m, pct, p, n = step(a, b, w, h)
                base = "K14" if b is k14 else ("опора" if b is op else "опора*")
                got[("shag", h, name, w, base)] = (m, pct, p)
    for r in ref:
        h, name, w = int(r["h"]), r["ryad"], r["okno"]
        key = ("uroven", h, name, w) if r["tip"] == "uroven" else ("shag", h, name, w, r["baza"])
        if key not in got:
            print("НЕТ в моём счёте:", key)
            bad += 1
            continue
        m, pct, p = got[key]
        n_cmp += 1
        ok = round(m, 6) == round(float(r["m17"]), 6) and abs(round(pct, 6) - round(float(r["razn_pct"]), 6)) < 1.5e-6
        if r["tip"] == "shag":
            pw = float(r["p_nw"])
            okp = (np.isnan(p) and np.isnan(pw)) or abs(p - pw) < 1.5e-6
            n_p += 1
            if not okp:
                print("p расходится:", key, "мой", round(p, 6), "файл", pw)
                bad += 1
        if not ok:
            print("М17/% расходится:", key, "мой", m, pct, "файл", r["m17"], r["razn_pct"])
            bad += 1
    print(f"строк файла сверено: {n_cmp}, из них p_NW: {n_p}; расхождений: {bad}")
    print(f"строк в файле: {len(ref)}; в моём счёте ключей: {len(got)}")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
