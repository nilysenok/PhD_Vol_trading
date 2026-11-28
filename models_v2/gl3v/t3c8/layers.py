"""T3, цикл 8: чистые функции механизмов (слой уровня KL1, сглаживание ln F, признаки долгой памяти, цель QLIKE, веса по возрасту).

Параметры объявлены в `docs/otchety/gl3v/T3/C8/C8_CARD.md` до счёта и не подбираются. Все функции причинные: значение строки
зависит только от строк с датой ≤ её даты (слой — от пар с t⁺ ≤ даты). После регистрации этот файл не правится.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import pit

HL_SM = 5  # полураспад сглаживания ln F, сессий
MEM = (("rv_126", "mean", 126), ("rvmax_66", "max", 66), ("rvmax_126", "max", 126))  # (имя, функция, окно); окно кончается днём t − 1
MEM_MIN = 22  # минимум наблюдений окна (раньше — NaN → 0, как у прочих признаков)
QCLIP, MAX_STEP = 8.0, 2.0  # |ln(RV/F)| в градиенте QLIKE не больше 8; выход листа до сжатия не больше 2
AGE_HALF_H1 = 1095  # полураспад веса по возрасту для h = 1, календарных дней


def level_layer(df: pd.DataFrame) -> pd.DataFrame:
    """Слой уровня KL1: F · exp(s²/2), s² — дисперсия ln(RV/F) по закрытым парам (t⁺ ≤ даты прогноза, все бумаги, ddof = 1; < 60 пар — 1).
    `df`: date, ticker, rv, f, tp. Определение — `kal.pit.factor(…, 'KL1')`, то же у листа Р5-HJ22."""
    return df.assign(f=df["f"].to_numpy(float) * pit.factor(df, "KL1"))


def smooth_lnf(df: pd.DataFrame, hl: float = HL_SM) -> pd.DataFrame:
    """EWMA ln F внутри бумаги по прошлым и текущей строке (adjust = False, первая строка бумаги — как есть); порядок строк сохраняется."""
    lam = 0.5 ** (1.0 / hl)
    o = df.sort_values(["ticker", "date"], kind="stable")
    ln = np.log(o["f"].to_numpy(float))
    sm = pd.Series(ln, index=o.index).groupby(o["ticker"].to_numpy()).transform(lambda s: s.ewm(alpha=1.0 - lam, adjust=False).mean())
    return df.assign(f=np.exp(sm.loc[df.index].to_numpy()))


def memory_features(pr: pd.DataFrame) -> np.ndarray:
    """Столбцы MEM по строкам `pr` (отсортирована по бумаге и дате): среднее / максимум RV за 126 / 66 / 126 сессий, окно кончается днём t − 1."""
    assert pr.groupby("ticker")["date"].apply(lambda s: s.is_monotonic_increasing).all(), "строки бумаги не по возрастанию даты"
    cols = []
    for _, fn, w in MEM:
        cols.append(pr.groupby("ticker")["rv"].transform(lambda s, fn=fn, w=w: getattr(s.rolling(w, min_periods=MEM_MIN), fn)().shift(1)).to_numpy(float))
    return np.column_stack(cols)


def qlike_objective(clip: float = QCLIP):
    """Цель LightGBM по f = ln F: L = r − ln r − 1, r = exp(y − f); градиент 1 − r, гессиан r (r считается при |y − f| ≤ clip)."""
    def obj(y_true, y_pred):
        r = np.exp(np.clip(np.asarray(y_true) - np.asarray(y_pred), -clip, clip))
        return 1.0 - r, r
    return obj


def age_weights(dates: pd.Series, half: float) -> np.ndarray:
    """Вес = 0,5^(возраст / half), возраст — календарные дни от последней даты fit-части (не от будущего)."""
    return 0.5 ** ((dates.max() - dates).dt.days.to_numpy(float) / half)
