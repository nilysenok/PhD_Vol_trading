"""K41: сила `polosa_10m` блока `razryv_otkr` — полоса по закрытиям 10-минутных баров (а не дней).

Контракт — `KARTOCHKA_27.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K41».
Для дня D: SMA и σ (ddof = 1) — по последним `okno` закрытиям баров основной сессии, закончившихся до первого бара дня D (бар дня D в окно не входит; окно
может захватывать несколько сессий). Нет `okno` баров до дня D либо нулевой размах окна — NaN (сигнала нет, как у K28).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def polosa(vh, d, okno):
    """(SMA, σ) по каждому дню ряда `vh` (`vnutridnevnye.Dni` d): окно — закрытия баров [nach − okno, nach) первого бара дня."""
    sma, sd = np.full(d.n, np.nan), np.full(d.n, np.nan)
    ok = d.nach >= okno
    if vh.n < okno or not ok.any():
        return sma, sd
    w = sliding_window_view(vh.c, okno)[d.nach[ok] - okno]
    sma[ok] = w.mean(axis=1)
    sd[ok] = np.where(np.ptp(w, axis=1) == 0.0, np.nan, np.std(w, axis=1, ddof=1))
    return sma, sd


def storony(o, sma, sd, porog):
    """(длинная, короткая): открытие дня ниже SMA − porog·σ — покупка; выше SMA + porog·σ — продажа (строго; NaN — сигнала нет)."""
    return o < sma - porog * sd, o > sma + porog * sd
