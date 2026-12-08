"""Слой К (Z08, карточка К08): календарный слой — два множителя по дате цели; календарь известен заранее, внешних данных нет.

Строки с признаком сессии выходного дня (`vyh_d` или `vyh_tp` = 1) в слой не входят: их ведёт В2, множитель 1, в оценку не попадают.
1. Множитель по дню недели даты цели (пн…пт; суббота основной сессии — без множителя): m̂ = 1 + n/(n + 100)·(m − 1), m — среднее rv/f известных строк группы.
2. Множитель по событию даты цели, оценённый по остаткам после первого (rv/(f·m̂₁), m̂₁ — множитель, применённый к строке на её дату): первая сессия после перерыва ≥ 4 календарных
   дней; сессии 1–10 января; день квартальной экспирации фьючерсов (третий четверг марта, июня, сентября, декабря); иначе — без события, множитель 1.
Оба общие для бумаг, расширяющееся окно (строка известна на дату d, если `tp` ≤ d — `smes.chislo_izvestnyh`), вес строки 1/(P·n бумаги группы) — как в слое В (`pravila_v.mnozhiteli`).
Событие определяется только по дате цели и календарю торговых дат (даты строк и их целей): выходные и праздники известны заранее. Приоритет при совпадении: перерыв, затем январь, затем
экспирация. Перерыв, внутри которого есть внеплановая остановка торгов (`NEPLAN`: 28.02–23.03.2022), событием не считается: на дату прогноза он не был известен.
Контроль к2: признаки берутся у даты, сдвинутой на `SDVIG_K2` торговых дня назад (дат до начала календаря нет — берётся первая).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pravila_v as V

K_STYAG_K, SDVIG_K2, MIN_PERERYV = 100, 3, 4
NEPLAN = (("2022-02-28", "2022-03-23"),)  # внеплановая остановка торгов акциями MOEX (включительно)
SOBYTIYA = {0: "bez_sobytiya", 1: "pereryv_4d", 2: "yanvar_1_10", 3: "ekspiraciya"}
DNI = {1: "pn", 2: "vt", 3: "sr", 4: "cht", 5: "pt"}


def kalendar_dat(*daty) -> np.ndarray:
    """Торговые даты календаря: уникальные даты строк и их целей (расписание торгов известно заранее), по возрастанию."""
    return np.unique(np.concatenate([np.asarray(x, "datetime64[ns]") for x in daty]))


def tretij_chetverg(dt) -> np.ndarray:
    """Третий четверг марта, июня, сентября или декабря — день квартальной экспирации (день месяца 15–21)."""
    d = pd.DatetimeIndex(np.asarray(dt, "datetime64[ns]"))
    return np.asarray((d.dayofweek == 3) & d.month.isin((3, 6, 9, 12)) & (d.day >= 15) & (d.day <= 21))


def pereryv_izvesten(dt, kal) -> np.ndarray:
    """Первая сессия после перерыва ≥ 4 календарных дней, известного заранее (без внеплановых остановок): пара (предыдущая торговая дата, dt) из календаря `kal`."""
    dt, kal = np.asarray(dt, "datetime64[ns]"), np.asarray(kal, "datetime64[ns]")
    i = np.searchsorted(kal, dt)
    if (i >= len(kal)).any() or (kal[np.minimum(i, len(kal) - 1)] != dt).any():
        raise ValueError("дата вне календаря торговых дат")
    prev = kal[np.maximum(i - 1, 0)]
    ok = (i > 0) & ((dt - prev) >= np.timedelta64(MIN_PERERYV, "D"))
    for a, b in NEPLAN:  # открытый интервал (prev, dt) пересекает окно остановки
        ok &= ~((prev < np.datetime64(b)) & (dt > np.datetime64(a)))
    return ok


def sobytie(dt, kal) -> np.ndarray:
    """Номер события даты цели: 1 — перерыв, 2 — 1–10 января, 3 — экспирация, 0 — нет."""
    d = pd.DatetimeIndex(np.asarray(dt, "datetime64[ns]"))
    s = np.zeros(len(d), int)
    s[tretij_chetverg(dt)] = 3
    s[np.asarray((d.month == 1) & (d.day <= 10))] = 2
    s[pereryv_izvesten(dt, kal)] = 1
    return s


def data_priznaka(date, tp):
    """Дата, по которой берутся календарные признаки строки: дата цели (мутация «по дате d» — подмена этой функции)."""
    return tp


def sdvinut(dt, kal, s: int) -> np.ndarray:
    """Дата `s` торговых дней назад по календарю `kal` (раньше начала календаря — первая дата)."""
    kal = np.asarray(kal, "datetime64[ns]")
    return kal[np.maximum(np.searchsorted(kal, np.asarray(dt, "datetime64[ns]")) - s, 0)]


def gruppy(date, tp, kal, isklyuch, sdvig: int = 0):
    """(группа дня недели 1…5, группа события 1…3) строки; 0 — вне слоя (выходная сессия, суббота, нет события)."""
    dt = np.asarray(data_priznaka(np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")), "datetime64[ns]")
    if sdvig:
        dt = sdvinut(dt, kal, sdvig)
    dow = pd.DatetimeIndex(dt).dayofweek.to_numpy()
    g1, g2 = np.where(dow <= 4, dow + 1, 0), sobytie(dt, kal)
    isklyuch = np.asarray(isklyuch, bool)
    return np.where(isklyuch, 0, g1), np.where(isklyuch, 0, g2)


def mnozhiteli_gruppy(ti, date, tp, rv, f, grp, k: float = K_STYAG_K):
    """(m̂, n) на строку: множитель своей группы (группа 0 — 1 и n = 0); группа — одна ячейка слоя В со своими известными строками."""
    grp = np.asarray(grp)
    m, n = np.ones(len(grp)), np.zeros(len(grp), int)
    for g in np.unique(grp[grp > 0]):
        msk = grp == g
        mg, ng = V.mnozhiteli(ti, date, tp, rv, f, msk.astype(int), k)
        m[msk], n[msk] = mg[msk], ng[msk]
    return m, n


def f_dlya_vtorogo(f, m1):
    """Прогноз, по которому считаются остатки второго множителя: после первого (мутация «не по остаткам» — подмена этой функции)."""
    return np.asarray(f, float) * np.asarray(m1, float)


def sloj_k(ti, date, tp, rv, f, isklyuch, kal=None, sdvig: int = 0, k: float = K_STYAG_K) -> dict:
    """Слой К: F = f·m̂₁·m̂₂ и составляющие (m1, m2, n1, n2, группы). `kal` — календарь торговых дат (по умолчанию даты строк и их целей); sdvig — контроль к2."""
    date, tp = np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")
    f = np.asarray(f, float)
    kal = kalendar_dat(date, tp) if kal is None else kal
    g1, g2 = gruppy(date, tp, kal, isklyuch, sdvig)
    m1, n1 = mnozhiteli_gruppy(ti, date, tp, rv, f, g1, k)
    m2, n2 = mnozhiteli_gruppy(ti, date, tp, rv, f_dlya_vtorogo(f, m1), g2, k)
    return dict(F=f * m1 * m2, m1=m1, m2=m2, n1=n1, n2=n2, g_dow=g1, g_sob=g2)
