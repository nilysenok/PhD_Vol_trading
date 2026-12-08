"""Слой Л и вариант Л2 (Z12, карточка К11): поправка на разброс ошибок. Для логнормальной ошибки среднее rv/f равно exp(σ²/2); множитель exp(0,5·(σ²_d − σ̄²_d)) меняет не средний уровень, а его распределение во времени.

На дату d (дата прогноза строки) берутся известные строки всех бумаг (`tp` ≤ d, `smes.chislo_izvestnyh`); ошибка e = ln(rv/f), f — прогноз ансамбля до слоя Л. Центр ē_d — расширяющееся среднее известных ошибок (общий для σ² и σ̄²).
σ²_d — среднее (e − ē_d)² с весом строки 0,5^(возраст/22), возраст — число ДАТ календаря панели между датой d и датой прогноза строки (полураспад в датах, не в строках); σ̄²_d — то же с равными весами.
Пока известных дат (дат с минимальным `tp` ≤ d, как `smes.Ryad.nk`) меньше 126 — множитель 1. Л2: σ²_d — среднее (e − ē_d)² известных строк той же корзины состояния (треть `s_rynok_otkl` по квантилям 1/3, 2/3 всех строк с датой ≤ d); корзина без известных строк — σ̄²_d.
Контроль (к2): множитель по датам циклически сдвинут на 250 дат.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import smes as S

POLURASPAD, MIN_DAT, SDVIG_KONTROL = 22, 126, 250


def proverit(rv, f) -> None:
    rv, f = np.asarray(rv, float), np.asarray(f, float)
    if not len(rv):
        raise ValueError("пустая лента")
    if not (np.isfinite(rv).all() and (rv > 0).all() and np.isfinite(f).all() and (f > 0).all()):
        raise ValueError("rv и f должны быть конечными и > 0")


def centr(S1, n):
    """Центр ошибок — расширяющееся среднее известных ошибок (мутация «не центрированы» — подмена на 0)."""
    return S1 / n


def vozrast(j, dj_izv, n_izv):
    """Возраст известных строк на дату с номером j — в датах календаря (мутация «в строках» — ранг строки среди известных)."""
    return j - dj_izv


def mnozhitel(s2, sb2):
    """exp(0,5·(σ² − σ̄²)) (мутация «без нормировки» — exp(0,5·σ²))."""
    return np.exp(0.5 * (s2 - sb2))


def kalendar(date, tp) -> tuple:
    """Календарь дат панели D, номер даты строки dj, число известных дат nk на каждую дату календаря (как `smes.Ryad.nk`)."""
    date, tp = np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")
    D, dj = np.unique(date, return_inverse=True)
    tmin = pd.Series(tp).groupby(date).min().to_numpy("datetime64[ns]")
    return D, dj, S.chislo_izvestnyh(np.sort(tmin), D)


def _izvestnye(date, tp, rv, f):
    proverit(rv, f)
    D, dj, nk = kalendar(date, tp)
    tp = np.asarray(tp, "datetime64[ns]")
    o = np.argsort(tp, kind="stable")
    cnt = S.chislo_izvestnyh(tp[o], D)
    e = np.log(np.asarray(rv, float) / np.asarray(f, float))[o]
    n = cnt.astype(float)
    c1 = np.r_[0.0, np.cumsum(e)][cnt]
    return D, dj, nk, o, cnt, e, n, c1


def _kvadraty(w, e, eb) -> float:
    """Σ w·(e − ē)² / Σ w."""
    return float((np.einsum("i,i->", w, e * e) - 2.0 * eb * np.einsum("i,i->", w, e) + eb * eb * w.sum()) / w.sum())  # einsum, не matmul: на macOS BLAS даёт ложные предупреждения


def mnozhiteli_l(date, tp, rv, f, sdvig: int = 0) -> dict:
    """Л: множитель на строку m (n,), по датам календаря: m_date, σ² (s2), σ̄² (sb2), число известных дат. `sdvig` > 0 — контроль: множитель по датам циклически сдвинут на `sdvig` дат."""
    D, dj, nk, o, cnt, e, n, c1 = _izvestnye(date, tp, rv, f)
    T, djo = len(D), dj[o]
    s2, sb2, m = np.full(T, np.nan), np.full(T, np.nan), np.ones(T)
    for j in range(T):
        k = int(cnt[j])
        if k == 0 or nk[j] < MIN_DAT:
            continue
        eb = float(centr(c1[j], n[j]))
        w = 0.5 ** (np.asarray(vozrast(j, djo[:k], k), float) / POLURASPAD)
        s2[j], sb2[j] = _kvadraty(w, e[:k], eb), _kvadraty(np.ones(k), e[:k], eb)
        m[j] = mnozhitel(s2[j], sb2[j])
    if sdvig:
        m = np.roll(m, sdvig)
    return dict(m=m[dj], m_date=m, s2=s2, sb2=sb2, nk=nk, D=D, dj=dj)


def mnozhiteli_l2(date, tp, rv, f, s) -> dict:
    """Л2: множитель на строку m (n,) по корзине состояния строки (треть `s` по квантилям 1/3, 2/3 всех строк с датой ≤ d); σ² корзины — среднее (e − ē)² известных строк корзины."""
    D, dj, nk, o, cnt, e, n, c1 = _izvestnye(date, tp, rv, f)
    s = np.asarray(s, float)
    if not np.isfinite(s).all():
        raise ValueError("состояние s не число")
    po_date = np.argsort(dj, kind="stable")
    dj_sorted, s_sorted = dj[po_date], s[po_date]
    m, s_o = np.ones(len(dj)), s[o]
    for j in range(len(D)):
        k = int(cnt[j])
        rows = po_date[np.searchsorted(dj_sorted, j, "left"): np.searchsorted(dj_sorted, j, "right")]
        if k == 0 or nk[j] < MIN_DAT or not len(rows):
            continue
        q1, q2 = np.quantile(s_sorted[: np.searchsorted(dj_sorted, j, "right")], [1 / 3, 2 / 3])
        b = (s_o[:k] > q1).astype(int) + (s_o[:k] > q2)
        eb = float(centr(c1[j], n[j]))
        nb = np.bincount(b, minlength=3).astype(float)
        sb2 = _kvadraty(np.ones(k), e[:k], eb)
        q = np.bincount(b, weights=e[:k] ** 2, minlength=3) - 2 * eb * np.bincount(b, weights=e[:k], minlength=3) + eb * eb * nb
        s2 = np.where(nb > 0, q / np.maximum(nb, 1.0), sb2)
        br = (s[rows] > q1).astype(int) + (s[rows] > q2)
        m[rows] = mnozhitel(s2[br], sb2)
    return dict(m=m)
