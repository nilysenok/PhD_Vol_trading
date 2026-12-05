"""Сравнение «XGBoost по тикерам» с HAR-J: чистые расчёты по кадрам, без чтения файлов (лист Т-сравнение).

Кадр XGBoost / общей модели: ticker, date (дата прогноза t), rv, loss (QLIKE строки), [tp]; кадр HAR-J: ticker, date, tp (дата цели), rv, loss, repl.
Объединение — по (ticker, date) = дата ПРОГНОЗА; tp и replacement — из HAR-J. Потеря QLIKE = r − ln r − 1, r = rv/f (формула протокола).
Окна (все — на общих строках двух рядов, rv > 0, цель не позже 31.12.2025, дата прогноза 2017–2025):
  dev — год даты прогноза ≤ 2021 и цель ≤ 31.12.2021; full — строгое; 2019 — год ДАТЫ ПРОГНОЗА; full_bez2022 — full без года даты 2022;
  full_bez_zamen — full без строк, где прогноз HAR-J заменён фильтром (repl).
М17 окна = среднее по 17 бумагам среднего дневных потерь бумаги (не среднее по строкам); разность = М17(XGBoost) − М17(HAR-J), отрицательная — XGBoost лучше.
Тест Диболда–Мариано: d_t = среднее по бумагам даты t от (потеря XGBoost − потеря HAR-J); H0: E d = 0; DM = d̄ / √(LRV/T);
LRV = γ0 + 2·Σ_{k=1..L}(1 − k/(L+1))·γ_k, γ_k = (1/T)·Σ_{t>k}(d_t − d̄)(d_{t−k} − d̄) (Ньюи–Уэст, ядро Бартлетта); L = max(5, h − 1);
двусторонний p = 2·(1 − Φ(|DM|)) по N(0,1). Справочно — тест проекта (`stat.core.dm_from_d`: лаг (45), HLN, t(T − 1)), двусторонний p = 2·min(p1, 1 − p1).
Модуль импортирует только проект и библиотеки по абсолютным путям: мутант теста — его копия во временном каталоге.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps

from models_v2.gl3v.common.stats import holm
from models_v2.gl3v.stat import core as pcore

N_TICKERS = 17
CUT_FULL = pd.Timestamp("2025-12-31")
CUT_DEV = pd.Timestamp("2021-12-31")
YEARS = tuple(range(2017, 2026))
WINDOWS = ("dev", "full", "2019", "full_bez2022", "full_bez_zamen")
REL_TOL = 1e-9


class Refusal(Exception):
    """Сравнение не считается: не 17 бумаг, дубли ключей, факты не совпали."""


def qlike(rv, f):
    """QLIKE = r − ln r − 1, r = rv/f."""
    r = np.asarray(rv, dtype=float) / np.asarray(f, dtype=float)
    return r - np.log(r) - 1.0


def _no_dups(df: pd.DataFrame, name: str) -> None:
    if df.duplicated(["ticker", "date"]).any():
        raise Refusal(f"{name}: дубли ключа (бумага, дата прогноза)")


def merge_pair(x: pd.DataFrame, hj: pd.DataFrame) -> pd.DataFrame:
    """Общие строки по (ticker, date прогноза): rv_x, rv_h, lx, lh, tp и repl — из HAR-J (tp_x — справочно, если есть)."""
    _no_dups(x, "XGBoost")
    _no_dups(hj, "HAR-J")
    xs = x.rename(columns={"rv": "rv_x", "loss": "lx", "tp": "tp_x"})
    cols = [c for c in ("ticker", "date", "rv_x", "lx", "tp_x") if c in xs.columns]
    hs = hj.rename(columns={"rv": "rv_h", "loss": "lh"})[["ticker", "date", "tp", "rv_h", "lh", "repl"]]
    return xs[cols].merge(hs, on=["ticker", "date"], how="inner").sort_values(["date", "ticker"]).reset_index(drop=True)


def check_facts(M: pd.DataFrame) -> dict:
    """Факт RV двух рядов на общих строках: наибольшее отн. расхождение (rv > 0) и согласие знака; расхождение > 1e-9 — Refusal."""
    pos = M["rv_h"] > 0
    if ((M["rv_x"] > 0) != pos).any():
        raise Refusal("rv: знак (rv > 0) у двух рядов расходится")
    rel = ((M["rv_x"] - M["rv_h"]).abs() / M["rv_h"])[pos]
    mx = float(rel.max()) if len(rel) else 0.0
    if mx > REL_TOL:
        raise Refusal(f"rv: наибольшее относительное расхождение {mx:.3e} > {REL_TOL:g}")
    tpm = int((M["tp_x"] != M["tp"]).sum()) if "tp_x" in M.columns else None
    return {"n_common": len(M), "max_rel": mx, "max_abs": float((M["rv_x"] - M["rv_h"]).abs().max()), "n_tp_mismatch": tpm}


def mask(M: pd.DataFrame, w: str) -> pd.Series:
    """Строки окна w (по году ДАТЫ ПРОГНОЗА, не цели; цель — только отсечкой)."""
    y = M["date"].dt.year
    base = y.between(YEARS[0], YEARS[-1]) & (M["tp"] <= CUT_FULL) & (M["rv_h"] > 0)
    if w == "full":
        return base
    if w == "dev":
        return base & (y <= 2021) & (M["tp"] <= CUT_DEV)
    if w == "2019":
        return base & (y == 2019)
    if w == "full_bez2022":
        return base & (y != 2022)
    if w == "full_bez_zamen":
        return base & ~M["repl"].astype(bool)
    raise KeyError(w)


def per_ticker(S: pd.DataFrame) -> pd.DataFrame:
    """Средний дневной QLIKE каждой бумаги окна: столбцы lx, lh."""
    return S.groupby("ticker")[["lx", "lh"]].mean()


def m17(q: pd.Series) -> float:
    """М17: равновзвешенное среднее по 17 бумагам; не 17 — отказ (бумаги не исключаются)."""
    if len(q) != N_TICKERS or q.isna().any():
        raise Refusal(f"бумаг {len(q)} из {N_TICKERS}: М17 не считается")
    return float(q.mean())


def daily_diff(S: pd.DataFrame) -> pd.Series:
    """d_t по датам прогноза: среднее по бумагам (потеря XGBoost − потеря HAR-J); отрицательная — XGBoost лучше."""
    return (S["lx"] - S["lh"]).groupby(S["date"]).mean().sort_index()


def lag_of(h: int) -> int:
    """Лаг Ньюи–Уэста: max(5, h − 1)."""
    return max(5, h - 1)


def nw_lrv(x, lag: int) -> float:
    """Долгосрочная дисперсия, ядро Бартлетта, γ_k = (1/T)·Σ(x_t − x̄)(x_{t−k} − x̄)."""
    x = np.asarray(x, dtype=float)
    T = len(x)
    xc = x - x.mean()
    v = float(xc @ xc) / T
    for k in range(1, min(lag, T - 1) + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * float(xc[k:] @ xc[:-k]) / T
    return v


def p_two(z: float) -> float:
    """Двусторонний p по N(0,1)."""
    return float(2.0 * sps.norm.sf(abs(z)))


def dm_hac(d, lag: int) -> dict:
    """DM по ряду d_t: статистика, двусторонний p, среднее; нулевая дисперсия — вырожденный случай (nan)."""
    d = np.asarray(d, dtype=float)
    T = len(d)
    lrv = nw_lrv(d, lag)
    mean = float(d.mean())
    if not lrv > 0.0:
        return {"T": T, "lag": lag, "mean_d": mean, "lrv": lrv, "dm": float("nan"), "p_two": float("nan")}
    z = mean / math.sqrt(lrv / T)
    return {"T": T, "lag": lag, "mean_d": mean, "lrv": lrv, "dm": z, "p_two": p_two(z)}


def p_project(d, h: int) -> float:
    """Справочно: двусторонний p теста проекта (лаг (45), HLN, t(T − 1)); `dm_from_d` считает «первый лучше» при d = потеря(второго) − потеря(первого)."""
    r = pcore.dm_from_d(-np.asarray(d, dtype=float), h)
    return float("nan") if r["degenerate"] else float(2.0 * min(r["p1"], 1.0 - r["p1"]))


def evaluate_window(M: pd.DataFrame, w: str, h: int) -> dict:
    """Все числа окна w: строки, даты, М17 обеих, разность, отношение, число бумаг «XGBoost лучше», DM."""
    S = M[mask(M, w)]
    q = per_ticker(S)
    mx, mh = m17(q["lx"]), m17(q["lh"])
    d = daily_diff(S).to_numpy()
    r = dm_hac(d, lag_of(h))
    return {"window": w, "n_rows": len(S), "n_dates": len(d), "n_tickers": len(q), "m17_x": mx, "m17_h": mh, "razn": mx - mh,
            "otnoshenie_pct": 100.0 * mx / mh, "n_luchshe": int((q["lx"] < q["lh"]).sum()), "mean_d": r["mean_d"], "lag": r["lag"],
            "dm": r["dm"], "p_two": r["p_two"], "p_two_proekt": p_project(d, h)}


def holm_family(ps: list) -> list:
    """Поправка Холма на семейство (три горизонта окна full): m = число p; nan — Refusal."""
    if not np.isfinite(ps).all():
        raise Refusal("Холм: p не конечен")
    return [float(v) for v in holm(np.array(ps, dtype=float), len(ps))]


def accounting(x: pd.DataFrame, hj: pd.DataFrame) -> dict:
    """Куда делись строки каждой стороны (порядок причин: дата вне 2017–2025, цель позже 31.12.2025 / неизвестна, rv ≤ 0, нет пары)."""
    out, keep = {}, {}
    for name, df in (("x", x), ("h", hj)):
        y = df["date"].dt.year
        tp = df["tp"] if "tp" in df.columns else pd.Series(pd.NaT, index=df.index)
        a = ~y.between(YEARS[0], YEARS[-1])
        b = ~a & (tp > CUT_FULL)
        c = ~a & ~b & tp.isna()
        d = ~a & ~b & ~c & (df["rv"] <= 0)
        ok = ~(a | b | c | d)
        keep[name] = df.loc[ok, ["ticker", "date"]]
        out[name] = {"n_file": len(df), "data_vne": int(a.sum()), "cel_posle_2025": int(b.sum()), "cel_neizvestna": int(c.sum()),
                     "rv_ne_polozh": int(d.sum()), "ostalos": int(ok.sum())}
    n_pair = len(keep["x"].merge(keep["h"], on=["ticker", "date"]))
    for name in ("x", "h"):
        out[name]["bez_pary"] = out[name]["ostalos"] - n_pair
    out["n_pair"] = n_pair
    out["n_repl_h"] = int(hj["repl"].astype(bool).sum())
    return out


def by_ticker_table(M: pd.DataFrame, windows=("full", "2019")) -> pd.DataFrame:
    """QLIKE бумаги обеих моделей по окнам: индекс — бумага; столбцы <окно>_x, <окно>_h."""
    parts = []
    for w in windows:
        q = per_ticker(M[mask(M, w)])
        parts.append(q.rename(columns={"lx": f"{w}_x", "lh": f"{w}_h"}))
    return pd.concat(parts, axis=1)


def by_year_table(M: pd.DataFrame) -> pd.DataFrame:
    """М17 года (среднее по бумагам года) обеих моделей, 2017–2025: строки года; n_tickers — бумаг с данными в году (М17 — только при 17)."""
    base = M[mask(M, "full")]
    rows = []
    for y in YEARS:
        S = base[base["date"].dt.year == y]
        q = per_ticker(S)
        full17 = len(q) == N_TICKERS
        rows.append({"god": y, "n_rows": len(S), "n_tickers": len(q), "m17_x": float(q["lx"].mean()) if full17 else float("nan"),
                     "m17_h": float(q["lh"].mean()) if full17 else float("nan")})
    t = pd.DataFrame(rows)
    t["razn"] = t["m17_x"] - t["m17_h"]
    return t


def compare(x: pd.DataFrame, hj: pd.DataFrame, h: int) -> dict:
    """Полное сравнение горизонта: факты, учёт строк, окна, по бумагам, по годам."""
    M = merge_pair(x, hj)
    facts = check_facts(M)
    wins = {w: evaluate_window(M, w, h) for w in WINDOWS}
    return {"facts": facts, "accounting": accounting(x, hj), "windows": wins, "by_ticker": by_ticker_table(M), "by_year": by_year_table(M)}
