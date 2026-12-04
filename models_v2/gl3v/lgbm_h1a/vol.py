"""H1-1: относительный объём дня. vol20_d = ln V_d − ln медианы(V_{d−20}…V_{d−1}); vol60 — окно 60.

V — вход `volume` панели (все бары дня d). Числитель — день d, знаменатель — только дни строго раньше d (PIT, № 162).
Окно (в строках бумаги) с < 10 наблюдений → NaN (Д4: константой не заполняется). V ≤ 0 → NaN.
`known_problems(fn)` — известный ответ на синтетике: честная функция даёт [], мутанты (№ 1, № 162, № 164) — непустой список.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOWS = {"vol20": 20, "vol60": 60}
MIN_OBS = 10


def _one(v: pd.Series, w: int) -> pd.Series:
    lv = v.where(v > 0)
    med = lv.rolling(w, min_periods=MIN_OBS).median().shift(1)  # окно V_{d−w}…V_{d−1}
    return np.log(lv) - np.log(med.where(med > 0))


def volume_feats(panel: pd.DataFrame) -> pd.DataFrame:
    """(date, ticker, vol20, vol60) по панели со столбцами date, ticker, volume (строки бумаги по возрастанию даты)."""
    p = panel[["date", "ticker", "volume"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    out = p[["date", "ticker"]].copy()
    for name, w in WINDOWS.items():
        out[name] = p.groupby("ticker", sort=False)["volume"].transform(lambda s, w=w: _one(s, w))
    return out.replace([np.inf, -np.inf], np.nan)


def _ref(v: np.ndarray, w: int) -> np.ndarray:
    """Эталон циклом: независимая реализация формулы карточки."""
    out = np.full(len(v), np.nan)
    for d in range(len(v)):
        prev = [x for x in v[max(0, d - w):d] if x > 0]  # строго раньше d
        if len(prev) >= MIN_OBS and v[d] > 0:
            out[d] = np.log(v[d]) - np.log(np.median(prev))
    return out


def synthetic() -> pd.DataFrame:
    """Две бумаги: A — 80 дней со скачками, нулём и пропуском; B — 12 дней (проверка независимости бумаг)."""
    rng = np.random.default_rng(5)
    a = np.exp(rng.normal(10, 0.5, 80))
    a[30], a[31] = 0.0, np.nan
    b = np.exp(rng.normal(14, 0.3, 12))
    d = pd.bdate_range("2019-01-01", periods=80)
    return pd.concat([pd.DataFrame({"date": d, "ticker": "A", "volume": a}),
                      pd.DataFrame({"date": d[:12], "ticker": "B", "volume": b})], ignore_index=True)


def known_problems(fn) -> list:
    """Сверка `fn(panel)` с эталоном и с ручным ответом (ln 4 при постоянном объёме 10 и объёме дня 40)."""
    bad = []
    s = synthetic()
    got = fn(s).sort_values(["ticker", "date"]).reset_index(drop=True)
    for t, g in s.sort_values(["ticker", "date"]).groupby("ticker"):
        for name, w in WINDOWS.items():
            exp, cur = _ref(g["volume"].to_numpy(float), w), got[got["ticker"] == t][name].to_numpy(float)
            if len(cur) != len(exp) or not np.allclose(cur, exp, rtol=0, atol=1e-12, equal_nan=True):
                bad.append(f"{t} {name}: расходится с эталоном")
    hand = pd.DataFrame({"date": pd.bdate_range("2019-01-01", periods=11), "ticker": "H", "volume": [10.0] * 10 + [40.0]})
    h = fn(hand).sort_values("date")
    if not np.isclose(h["vol20"].iloc[10], np.log(4.0), atol=1e-12) or not np.isclose(h["vol60"].iloc[10], np.log(4.0), atol=1e-12):
        bad.append("ручной ответ ln 4 не получен")
    if h["vol20"].iloc[:10].notna().any():
        bad.append("окно < 10 наблюдений должно давать NaN")
    return bad
