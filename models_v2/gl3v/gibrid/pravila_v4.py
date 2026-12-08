"""Слой В4 (Z10, карточка К10): начальное знание о сессиях выходного дня — множитель ячейки В2 с априором из рабочих суббот.

Рабочая суббота — дата-суббота без признака сессии выходного дня (`rabochaya_subbota`: суббота, `vyh` = 0, не позже d). Априор на дату d: a = 1 + n/(n + 30)·(r̄ − 1), r̄ — среднее rv/f известных строк (`tp` ≤ d, `smes.chislo_izvestnyh`)
с целью в рабочую субботу (для ячеек с целью в сессию выходного дня) или с датой прогноза в рабочую субботу (для ячеек с датой прогноза в сессию выходного дня; ячейка (1,1) — по дате прогноза), n — число таких строк.
Множитель (основное чтение): слой В2 (`pravila_v2.mnozhiteli_bumag`; строки ДВ в оценку не входят), где «1» в обоих стягиваниях (множитель ячейки к 1 с весом n_яч/(n_яч + 30), множитель бумаги к ячейке) заменена априором a:
m = m_В2 + (1 − w_б)(1 − w)(a − 1) (`popravka`). Пока строк ячейки нет — m = a (а не 1); с накоплением строк настоящих выходных сессий априор замещается оценкой В2 с весом n/(n + 30); при a = 1 — В2 точно.
Справочное чтение «смесь» (`smes`): m = (1 − w)·a + w·m_В2 (буквально по карточке) — оценка В2 уже стянута к 1, ячейки с множителем далеко от 1 стянуты дважды. Ячейка (0,0) — 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pravila_dv as DV, pravila_v as V, pravila_v2 as V2, smes as S

K_APRIOR = 30
K_YACHEJKA = 30


def rabochaya_subbota(day, vyh) -> np.ndarray:
    """Дата — рабочая суббота: суббота без признака выходной сессии. Признак строки — функция только её даты (даты прогноза или цели) и календаря, известного заранее; в оценку на d строка входит лишь при `tp` ≤ d,
    поэтому дат позже d классификация не использует (проверка — подмена признаков и дат строк позже d в тестах)."""
    return (pd.DatetimeIndex(np.asarray(day, "datetime64[ns]")).dayofweek.to_numpy() == 5) & (np.asarray(vyh, float) == 0)


def apriory(date, tp, rv, f, flag) -> tuple:
    """(a, n) на строку: априор по известным строкам с признаком `flag` (tp ≤ дата строки); нет известных строк — a = 1, n = 0."""
    date, tp = np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")
    r = np.asarray(rv, float) / np.asarray(f, float)
    i = np.flatnonzero(np.asarray(flag, bool))
    o = i[np.argsort(tp[i], kind="stable")]
    cs = np.r_[0.0, np.cumsum(r[o])]
    n = S.chislo_izvestnyh(tp[o], date)
    with np.errstate(invalid="ignore", divide="ignore"):
        sred = np.where(n > 0, cs[n] / np.maximum(n, 1), 1.0)
    return 1.0 + n / (n + K_APRIOR) * (sred - 1.0), n


def popravka(a, n_yach, nb) -> np.ndarray:
    """Поправка к множителю В2 от априора: (1 − w_б)(1 − w)(a − 1), w = n_яч/(n_яч + 30), w_б = n_б/(n_б + 30). Это В2, где «1» в обоих стягиваниях (ячейка к 1, бумага к ячейке) заменена априором a:
    m_В4 = m_В2 + поправка; при a = 1 или большом n — В2; пока строк ячейки нет — a. Мутация (в) «априор не замещается оценкой В2» — подмена на (a − 1) без затухания."""
    n_yach, nb = np.asarray(n_yach, float), np.asarray(nb, float)
    return (1.0 - nb / (nb + K_YACHEJKA)) * (1.0 - n_yach / (n_yach + K_YACHEJKA)) * (np.asarray(a, float) - 1.0)


def mnozhiteli_v4(ti, date, tp, rv, f, vyh_d, vyh_tp, iskl=None, smes: bool = False) -> dict:
    """Множитель В4 на строку: m, априор a, n рабочих суббот, n_яч, m_В2 (множитель бумаги), код ячейки. Вне ячеек выходных — 1.

    Основное чтение (`smes` = False): априор заменяет единицу в стягиваниях В2 (`popravka`). Справочное чтение «смесь» (`smes` = True; карточка: «априор замещается оценкой В2 с весом n/(n + 30)»):
    m = (1 − w)·a + w·m_В2 — оценка В2 уже стянута к 1, поэтому множители далёких от 1 ячеек стянуты дважды."""
    rv, f = np.asarray(rv, float), np.asarray(f, float)
    if not (np.isfinite(rv).all() and (rv > 0).all() and np.isfinite(f).all() and (f > 0).all()):
        raise ValueError("rv и f должны быть конечными и > 0")
    vd, vt = np.asarray(vyh_d, float), np.asarray(vyh_tp, float)
    yach, tp_o = V.nomer_yacheyki(vd, vt), DV.tp_ocenki(tp, iskl)
    m2, nb, _ = V2.mnozhiteli_bumag(ti, date, tp_o, rv, f, yach)
    _, n_yach = V.mnozhiteli(ti, date, tp_o, rv, f, yach)
    a_d, n_d = apriory(date, tp, rv, f, rabochaya_subbota(date, vd))  # строки с датой прогноза в рабочую субботу
    a_t, n_t = apriory(date, tp, rv, f, rabochaya_subbota(tp, vt))  # строки с целью в рабочую субботу
    po_date = (yach == 1) | (yach == 3)
    a, n = np.where(po_date, a_d, a_t), np.where(po_date, n_d, n_t)
    w = n_yach / (n_yach + K_YACHEJKA)
    m4 = (1.0 - w) * a + w * m2 if smes else m2 + popravka(a, n_yach, nb)
    return dict(m=np.where(yach > 0, m4, 1.0), a=np.where(yach > 0, a, 1.0), n_subbot=np.where(yach > 0, n, 0), n_yach=n_yach, m_v2=m2, yach=yach)
