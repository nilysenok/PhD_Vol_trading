"""Z04: проверка сдвига (Д1) каждого нового столбца и тест «значение на дату d не меняется при подмене данных после d».

Корреляция столбца x_d (ln f для прогнозов) с ln RV дня d+s бумаги, s = −2…+1 (RV из истории `period2/matrica_234_period2`, по торговым дням бумаги); последний известный день на d — это s = 0.
Максимум при s = +1 — утечка (столбец знает завтрашний день). Максимум при s < 0 у медленных рядов — замечание, не утечка. Флаги-календари: корреляция справочная, вердикт — по подмене данных.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SDVIGI = (-2, -1, 0, 1)
KALENDAR = ("dow_", "vyh_", "kal_", "div_", "cbr_")


def _lnrv(hist: pd.DataFrame) -> pd.DataFrame:
    h = hist.sort_values(["ticker", "date"])[["ticker", "date", "rv"]].copy()
    h["ln"] = np.where(h["rv"] > 0, np.log(np.where(h["rv"] > 0, h["rv"], 1.0)), np.nan)
    for s in SDVIGI:
        h[f"y{s}"] = h.groupby("ticker")["ln"].shift(-s)  # RV дня d+s: shift(-s) у бумаги
    return h.drop(columns=["rv", "ln"])


PLOSKO = 0.02  # максимум выше корреляции при s = 0 меньше чем на это — профиль плоский, вердикт даёт подмена данных (Д1: «вторая проверка»)


def vyvod(c: str, smax, v: np.ndarray) -> str:
    """Вердикт по |corr| при сдвигах `SDVIGI` (v)."""
    if c.startswith(KALENDAR):
        return "п/п"
    if smax == 0:
        return "ок"
    if v.max() - v[SDVIGI.index(0)] < PLOSKO:
        return "плоский профиль"
    return "утечка?" if smax == 1 else "замечание: максимум назад"


def korrelyaciya(p: pd.DataFrame, cols, hist: pd.DataFrame) -> pd.DataFrame:
    """Строка на столбец: corr при каждом s, s максимума по |corr|, число пар, вердикт."""
    y = p[["ticker", "date"]].merge(_lnrv(hist), on=["ticker", "date"], how="left")
    rows = []
    for c in cols:
        x = p[c].to_numpy(float)
        x = np.log(np.where(x > 0, x, np.nan)) if c.startswith("f_") else x  # все `f_*` — прогнозы RV, берём логарифм
        r = {}
        for s in SDVIGI:
            ok = np.isfinite(x) & y[f"y{s}"].notna().to_numpy()
            r[s] = float(np.corrcoef(x[ok], y.loc[ok, f"y{s}"].to_numpy())[0, 1]) if ok.sum() > 30 and np.std(x[ok]) > 0 else np.nan
        v = np.array([abs(r[s]) if np.isfinite(r[s]) else -1 for s in SDVIGI])
        smax = SDVIGI[int(v.argmax())] if (v >= 0).any() else None
        verdikt = vyvod(c, smax, v)
        rows.append(dict(stolbec=c, **{f"s{s:+d}": r[s] for s in SDVIGI}, smax=smax, n=int(np.isfinite(x).sum()), verdikt=verdikt))
    return pd.DataFrame(rows)


def podmena_posle(hist: pd.DataFrame, D, seed: int = 0) -> pd.DataFrame:
    """Копия истории, где rv, jump, bv, close строк с датой > D умножены на случайные множители (данные «из будущего» подменены)."""
    h = hist.copy()
    rng = np.random.default_rng(seed)
    m = (h["date"] > pd.Timestamp(D)).to_numpy()
    for c in ("rv", "jump", "bv", "close"):
        h.loc[m, c] = h.loc[m, c].to_numpy(float) * rng.uniform(0.3, 3.0, int(m.sum()))
    return h


def razlichiya(a: pd.DataFrame, b: pd.DataFrame, cols, D) -> int:
    """Число ячеек столбцов `cols` в строках date ≤ D, где a и b различаются (NaN = NaN); таблицы одного ключа и порядка."""
    m = (a["date"] <= pd.Timestamp(D)).to_numpy()
    x, y = a.loc[m, cols].to_numpy(float), b.loc[m, cols].to_numpy(float)
    return int((~((x == y) | (np.isnan(x) & np.isnan(y)))).sum())


def utechka_sostoyaniya(fn, hist: pd.DataFrame, cols, D) -> int:
    """fn(история) → (ticker, date, cols…). Ноль — значения на даты ≤ D не зависят от данных после D."""
    a = fn(hist).sort_values(["ticker", "date"]).reset_index(drop=True)
    b = fn(podmena_posle(hist, D)).sort_values(["ticker", "date"]).reset_index(drop=True)
    return razlichiya(a, b, list(cols), D)
