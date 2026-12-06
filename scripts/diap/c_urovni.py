"""Ц1: уровни дня, ATR, средний объём, флаги тренда и рынка, три VWAP (контракт `docs/plany/diap/C_KONTRAKT.md`, 2.1, 3).

Всё, что известно в баре t, считается по данным строго раньше дня бара (уровни, ATR, объём, флаги) либо по барам до t включительно
(VWAP). Дневной бар — свёртка баров рабочего таймфрейма этого дня (часы 10…18), не `ohlcv_daily_full`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SMA_DLINY = (50, 100, 200)  # длины SMA флагов (других в формате варианта нет)
ATR_DNEJ = 14  # простое среднее 14 TR, не сглаживание Уайлдера (контракт, 7.6)
OBEM_DNEJ = 20  # средний объём одного бара за 20 предыдущих торговых дней
STOLBCY_URONI = ["P", "R1", "S1", "R2", "S2", "atr", "obem_sr"]
STOLBCY_FLAGI = ["tr_bum_%d" % n for n in SMA_DLINY] + ["tr_rynok_%d" % n for n in SMA_DLINY]
STOLBCY_VWAP = ["vwap_den", "vwap_ned", "vwap_mes"]
STOLBCY = STOLBCY_URONI + STOLBCY_FLAGI + STOLBCY_VWAP


def dnevnye(bary):
    """Дневные бары одной бумаги из её баров (по возрастанию `vremya`): индекс `den`; open/high/low/close/volume и `nbar` — число баров."""
    g = bary.groupby("den", sort=True)
    return pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                         "close": g["close"].last(), "volume": g["volume"].sum(), "nbar": g["close"].size()})


def urovni_dnej(dn):
    """Уровни и показатели дня D по дням строго раньше D (индекс — `den`): P, R1, S1, R2, S2, atr, obem_sr; NaN — «ещё не определено».

    TR дня определён со второго дня (нужно закрытие предыдущего); ATR — среднее 14 последних TR до D (первый ATR — на 16-й день)."""
    h, lo, c = dn["high"], dn["low"], dn["close"]
    ph, pl, pc = h.shift(1), lo.shift(1), c.shift(1)
    p = (ph + pl + pc) / 3.0
    tr = np.fmax(np.fmax(h - lo, (h - pc).abs()), (lo - pc).abs()).where(pc.notna())
    obem = dn["volume"].rolling(OBEM_DNEJ).sum().shift(1) / dn["nbar"].rolling(OBEM_DNEJ).sum().shift(1)
    return pd.DataFrame({"P": p, "R1": 2.0 * p - pl, "S1": 2.0 * p - ph, "R2": p + (ph - pl), "S2": p - (ph - pl),
                         "atr": tr.rolling(ATR_DNEJ).mean().shift(1), "obem_sr": obem})


def znak_sma(close, n):
    """Знак (закрытие − SMA n) по ряду закрытий дней: int8 +1 выше, −1 ниже, 0 — SMA ещё нет или равенство. SMA включает само закрытие."""
    z = np.sign(close - close.rolling(n).mean())
    return z.fillna(0).astype("int8")


def flagi_bumagi(dn):
    """Флаги тренда бумаги `tr_bum_N` на день D: знак закрытия предыдущего дня бумаги против её SMA N (первый день — 0)."""
    return pd.DataFrame({"tr_bum_%d" % n: znak_sma(dn["close"], n).shift(1, fill_value=0).astype("int8") for n in SMA_DLINY})


def flagi_rynka(imoex_dni, dni):
    """Флаги рынка `tr_rynok_N` для дней `dni` (DatetimeIndex/массив `den`): знак закрытия IMOEX против его SMA N на последний день
    индекса строго раньше `den` (индекса раньше нет — 0). `imoex_dni` — Series закрытий по дням, по возрастанию."""
    ix = imoex_dni.sort_index()
    if not len(ix):
        return pd.DataFrame({"tr_rynok_%d" % n: np.zeros(len(dni), dtype="int8") for n in SMA_DLINY})
    pos = np.searchsorted(ix.index.values, np.asarray(dni, dtype="datetime64[ns]"), side="left") - 1
    out = {}
    for n in SMA_DLINY:
        z = znak_sma(ix, n).to_numpy()
        out["tr_rynok_%d" % n] = np.where(pos >= 0, z[np.maximum(pos, 0)], 0).astype("int8")
    return pd.DataFrame(out)


def vwap(bary, kak):
    """VWAP на закрытии бара (бар t входит) от якоря: `den` — первый бар дня, `ned` — понедельник ISO, `mes` — календарный месяц.
    Цена бара (H+L+C)/3; Σобъём = 0 — NaN. `bary` — бары одной бумаги по возрастанию `vremya`."""
    den = bary["den"]
    if kak == "den":
        kl = den
    elif kak == "ned":
        kl = den - pd.to_timedelta(den.dt.dayofweek, unit="D")
    elif kak == "mes":
        kl = den.dt.year * 12 + den.dt.month
    else:
        raise ValueError("vwap: якорь %r не из den, ned, mes" % (kak,))
    v = bary["volume"].astype("float64")
    tip = (bary["high"] + bary["low"] + bary["close"]) / 3.0
    chisl = (tip * v).groupby(kl).cumsum()
    znam = v.groupby(kl).cumsum()
    return (chisl / znam.where(znam != 0)).astype("float64")


def urovni_bumagi(bary, imoex_dni):
    """Шестнадцать столбцов раздела 2.1 для баров одной бумаги (в порядке `STOLBCY`), индекс как у `bary`.
    `bary` — по возрастанию `vremya`, столбцы `den`, open, high, low, close, volume; `imoex_dni` — закрытия IMOEX по дням."""
    dn = dnevnye(bary)
    pos = np.searchsorted(dn.index.values, bary["den"].to_numpy(dtype="datetime64[ns]"))
    ur = urovni_dnej(dn)
    fb = flagi_bumagi(dn)
    cols = {c: ur[c].to_numpy()[pos] for c in STOLBCY_URONI}
    cols.update({c: fb[c].to_numpy()[pos] for c in fb.columns})
    fr = flagi_rynka(imoex_dni, dn.index.values)
    cols.update({c: fr[c].to_numpy()[pos] for c in fr.columns})
    out = pd.DataFrame(cols, index=bary.index)
    for k in ("den", "ned", "mes"):
        out["vwap_" + k] = vwap(bary, k)
    return out[STOLBCY]
