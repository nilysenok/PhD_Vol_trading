"""Слой Эс (Z37, карточка К21, часть Г): степенное среднее десяти правил ансамбля Э+ вместо геометрического (h1, h5, h22).

Э_p = (среднее F_k^p)^(1/p) по десяти правилам (`pravila_ea.pravila`: F10 — ряды с g², F10_0 — без g² для Э⁰); p = 0 — геометрическое (`pravila_v.ansambl`, побитно Г17д). Сетка p ∈ {−1; −0,5; 0; 0,5; 1; 2; 4}.
p — общий для бумаг; на первую дату месяца — минимум среднего QLIKE сведённого прогноза Э_p (с g²) по известным строкам (tp ≤ d₀, `pravila_nk.ocenit_param`); до 252 известных дат p = 0; ничья — ближайшее к 0. Остальная цепочка (ДК, В4) без изменений.
Контроль (как контроль круга 8: сдвиг по датам на 250): ряд p по датам календаря сдвинут циклически на 250 дат, E и Э⁰ — степенные средние со сдвинутым p. Мутация (д) — `pravila_nk.chislo_izvestnyh` (p выбран по всей выборке).
"""
from __future__ import annotations

import numpy as np

from . import pravila_l as PL, pravila_m as PM, pravila_nk as PN, pravila_v as V

P_SETKA = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0])
SDVIG_KONTROL = PN.SDVIG_KONTROL


def stepennoe(F, p: float) -> np.ndarray:
    """Степенное среднее по столбцам (n, K) → (n,); p = 0 — геометрическое (`pravila_v.ansambl`); прогноз ≤ 0 или нечисло — отказ."""
    F = np.asarray(F, float)
    if p == 0.0:
        return V.ansambl(F)
    if not (np.isfinite(F).all() and (F > 0).all()):
        raise ValueError("прогноз правила не число или ≤ 0")
    a = p * np.log(F)
    m = a.max(axis=1, keepdims=True)
    return np.exp((m[:, 0] + np.log(np.exp(a - m).mean(axis=1))) / p)


def kandidaty(F) -> np.ndarray:
    """(n, 7): степенные средние по сетке `P_SETKA`."""
    return np.column_stack([stepennoe(F, float(p)) for p in P_SETKA])


def vybrat(kand, p_row) -> np.ndarray:
    """Столбец кандидата по значению p строки (p обязано быть из сетки)."""
    i = np.argmax(P_SETKA[None, :] == np.asarray(p_row, float)[:, None], axis=1)
    if not (P_SETKA[i] == np.asarray(p_row, float)).all():
        raise ValueError("p вне сетки")
    return kand[np.arange(len(i)), i]


def sloj_es(date, tp, rv, tid, F10, F10_0, sdvig: int = 0, p=None) -> dict:
    """Слой Эс на строках (по бумаге и дате): Э, Э⁰ со степенным средним, p по датам календаря и по строкам (`p_row`), таблица месяцев. `sdvig` > 0 — контроль (p по датам сдвинут циклически на `sdvig` дат); `p` — готовый p по датам."""
    tid, rv = np.asarray(tid), np.asarray(rv, float)
    PM.proverit_poryadok(date, tid)
    KE, KE0 = kandidaty(F10), kandidaty(F10_0)
    PL.proverit(rv, KE[:, 0])
    D, dj, _ = PL.kalendar(date, tp)
    tab = None
    if p is None:
        r = PN.ocenit_param(date, tp, rv[:, None] / KE + np.log(KE), P_SETKA, 0.0)
        p, tab = r["param"], r["tab"]
    p = np.asarray(p, float)
    if sdvig:
        p = np.roll(p, sdvig)
    return dict(E=vybrat(KE, p[dj]), E0=vybrat(KE0, p[dj]), p=p, p_row=p[dj], tab=tab)
