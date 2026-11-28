"""T3, цикл 9 (Р5-LGB22): чистые функции механизмов h = 22 — цели подотрезков, рыночные признаки, признаки долгосрочного уровня, контрольные сдвиги.

Карточка `docs/otchety/gl3v/T3/C9/C9_CARD.md` (раздел h22, «правка кодера»). Все окна кончаются днём t включительно (RV дня t известна на t, как признак `rv`
в 234 признаках); цели подотрезков кончаются днём t⁺ = t + 22 строки бумаги. Панель отсортирована по (ticker, date). После регистрации этот файл не правится.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-10
NEAR, FAR = (1, 5), (6, 22)  # подотрезки цели: сессии t+1…t+5 и t+6…t+22
W_NEAR, W_FAR = 5 / 22, 17 / 22  # веса: длины подотрезков / 22 — взвешенное среднее подотрезков = среднее RV за [t+1, t+22] (yc22)
MK_COLS = ("mk_d", "mk_w", "mk_m", "dv_w", "dv_m")
LV_COLS = ("lv252", "lv504", "gp252", "gp504")
LV_WIN = ((252, 126), (504, 252))  # (окно, минимум наблюдений)
CTRL_SEED, CTRL_N, CTRL_FIRST = 20261211, 20, 252


def check_sorted(panel: pd.DataFrame) -> None:
    ok = panel.groupby("ticker", sort=False)["date"].apply(lambda s: s.is_monotonic_increasing).all()
    assert ok and panel["ticker"].is_monotonic_increasing, "панель не отсортирована по (ticker, date)"


def block_mean(rv: pd.Series, a: int, b: int) -> pd.Series:
    """Среднее RV за сессии t+a…t+b (по строкам бумаги); последняя использованная сессия — t+b ≤ t⁺ при b ≤ 22; хвост бумаги — NaN."""
    return rv.rolling(b - a + 1).mean().shift(-b)


def block_targets(panel: pd.DataFrame) -> pd.DataFrame:
    """date, ticker, yn (среднее RV за t+1…t+5), yf (среднее RV за t+6…t+22); 5·yn + 17·yf = 22·yc22 (тождество, проверяется тестом)."""
    check_sorted(panel)
    by = panel.groupby("ticker", sort=False)["rv"]
    return panel[["date", "ticker"]].assign(yn=by.transform(lambda s: block_mean(s, *NEAR)), yf=by.transform(lambda s: block_mean(s, *FAR)))


def _ln(panel: pd.DataFrame) -> pd.Series:
    return pd.Series(np.log(panel["rv"].to_numpy(float) + EPS), index=panel.index)


def _roll_series(s: pd.Series, lag: int) -> pd.Series:
    return pd.Series(np.roll(s.to_numpy(), lag), index=s.index) if lag else s


def market_features(panel: pd.DataFrame, lag: int = 0) -> pd.DataFrame:
    """date, ticker + MK_COLS. m_t — среднее ln RV по бумагам, торговавшим в день t (включая свою); mk_d = m_t, mk_w / mk_m — средние m за 5 / 22 даты, кончающиеся t
    (окно по датам); dv_w / dv_m — среднее ln RV своей бумаги за 5 / 22 строки минус mk_w / mk_m. `lag` ≠ 0 — контроль к2: ряд m циклически сдвинут на lag дат."""
    check_sorted(panel)
    lr = _ln(panel)
    m = _roll_series(lr.groupby(panel["date"]).mean().sort_index(), lag)
    mw, mm = m.rolling(5, min_periods=5).mean(), m.rolling(22, min_periods=22).mean()
    by = lr.groupby(panel["ticker"], sort=False)
    own5 = by.transform(lambda s: s.rolling(5, min_periods=5).mean())
    own22 = by.transform(lambda s: s.rolling(22, min_periods=22).mean())
    d = panel["date"]
    out = panel[["date", "ticker"]].copy()
    out["mk_d"], out["mk_w"], out["mk_m"] = d.map(m).to_numpy(), d.map(mw).to_numpy(), d.map(mm).to_numpy()
    out["dv_w"], out["dv_m"] = own5.to_numpy() - out["mk_w"].to_numpy(), own22.to_numpy() - out["mk_m"].to_numpy()
    return out


def roll_within(x: np.ndarray, groups: np.ndarray, lag: int) -> np.ndarray:
    """Циклический сдвиг массива на lag позиций внутри каждой группы (порядок строк группы сохранён; между группами ничего не переносится)."""
    out = np.array(x, dtype=float, copy=True)
    for ix in pd.DataFrame({"g": np.asarray(groups)}).groupby("g").indices.values():
        ix = np.sort(ix)
        out[ix] = np.roll(out[ix], lag)
    return out


def level_features(panel: pd.DataFrame, lag: int = 0) -> pd.DataFrame:
    """date, ticker + LV_COLS: lv252 / lv504 — среднее ln RV своей бумаги за 252 / 504 строки (минимум 126 / 252, иначе NaN — родной пропуск, не константа),
    gp252 / gp504 — среднее ln RV за 22 строки минус lv252 / lv504. Окна кончаются днём t. `lag` ≠ 0 — контроль к2: четыре столбца циклически сдвинуты внутри бумаги."""
    check_sorted(panel)
    by = _ln(panel).groupby(panel["ticker"], sort=False)
    own22 = by.transform(lambda s: s.rolling(22, min_periods=22).mean()).to_numpy()
    out = panel[["date", "ticker"]].copy()
    for w, mn in LV_WIN:
        out[f"lv{w}"] = by.transform(lambda s, w=w, mn=mn: s.rolling(w, min_periods=mn).mean()).to_numpy()
        out[f"gp{w}"] = own22 - out[f"lv{w}"].to_numpy()
    if lag:
        for c in LV_COLS:
            out[c] = roll_within(out[c].to_numpy(), panel["ticker"].to_numpy(), lag)
    return out[["date", "ticker", *LV_COLS]]


def attach(pr: pd.DataFrame, F: pd.DataFrame, cols) -> np.ndarray:
    """Значения столбцов `cols` таблицы F для строк `pr` (ключ date, ticker, один к одному); порядок строк pr сохраняется."""
    m = pr[["date", "ticker"]].merge(F[["date", "ticker", *cols]], on=["date", "ticker"], how="left", validate="one_to_one")
    assert len(m) == len(pr) and (m["date"].to_numpy() == pr["date"].to_numpy()).all(), "порядок строк нарушен"
    return m[list(cols)].to_numpy(float)


def lags(n_min: int) -> list:
    """Лаги контроля к2: 252 и 19 случайных из [253, n_min − 252] (`default_rng(20261211)`, без повторов); n_min — число строк самой короткой бумаги или дат."""
    rng = np.random.default_rng(CTRL_SEED)
    return [CTRL_FIRST] + sorted(int(v) for v in rng.choice(np.arange(CTRL_FIRST + 1, n_min - CTRL_FIRST + 1), CTRL_N - 1, replace=False))


def p_perm(d1_cand: float, d1_ctrl) -> tuple:
    """(k, p): k — число реализаций контроля с D1 не выше D1 кандидата; p = (1 + k) / (n + 1)."""
    k = int(sum(float(v) <= float(d1_cand) for v in d1_ctrl))
    return k, (1 + k) / (len(list(d1_ctrl)) + 1)
