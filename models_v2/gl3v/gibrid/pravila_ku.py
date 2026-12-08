"""Слой Ку (Z09, карточка К09): устойчивый множитель дня недели даты цели.

Группа строки — день недели даты цели (пн…пт = 1…5), общая для бумаг; строки сессий выходного дня (`iskl`: их ведут В2 и В3) и суббота основной сессии — вне слоя (множитель 1, в оценку не входят).
Оценка группы g на дату d: среднее усечённых отношений r = min(rv/f, 10) по строкам группы с tp ≤ d (`smes.chislo_izvestnyh`) в окне из последних 504 известных дат цели,
делённое на то же среднее по всем строкам окна во всех группах (нормировка: меняет только распределение по дням недели, не общий уровень);
стягивание m̂ = 1 + n/(n + 100)·(m − 1), n — число строк группы в окне. Нет строк группы или окна — 1. Все строки входят с равным весом (без весов бумаг).
Контроль: метки дня недели переставлены случайно один раз (зерно 20261208) между торговыми днями цели — привязка метки ко дню разрушена, частоты меток те же.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import smes as S

OKNO, K_STYAG_KU, USECHENIE, SEED_KONTROL = 504, 100, 10.0, 20261208


def data_dnya(date, tp):
    """Дата, по которой берётся день недели строки: дата цели (мутация «по дате прогноза» — подмена этой функции)."""
    return tp


def normirovka(sred_gruppy, sred_vsekh):
    """Множитель группы до стягивания: среднее группы, делённое на среднее по всем группам окна (мутация «не нормирован» — возврат `sred_gruppy`)."""
    return sred_gruppy / sred_vsekh


def gruppy(date, tp, iskl, kontrol: bool = False, seed: int = SEED_KONTROL) -> np.ndarray:
    """Группа дня недели 1…5 на строку, 0 — вне слоя; `kontrol` — метки дней переставлены (одна перестановка торговых дней цели с днём недели пн…пт)."""
    dt = np.asarray(data_dnya(np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")), "datetime64[ns]")
    u, inv = np.unique(dt, return_inverse=True)
    lab = pd.DatetimeIndex(u).dayofweek.to_numpy()
    lab = np.where(lab <= 4, lab + 1, 0)
    if kontrol:
        idx = np.flatnonzero(lab > 0)
        lab[idx] = lab[idx][np.random.default_rng(seed).permutation(len(idx))]
    return np.where(np.asarray(iskl, bool), 0, lab[inv.reshape(-1)])


def sloj_ku(date, tp, rv, f, iskl, kontrol: bool = False, okno: int = OKNO, k: float = K_STYAG_KU) -> dict:
    """Слой Ку: F = f·m̂ и составляющие (m, n — число строк группы в окне, grp). Нет строк — множитель 1."""
    date, tp = np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")
    rv, f = np.asarray(rv, float), np.asarray(f, float)
    if not (np.isfinite(rv).all() and (rv > 0).all() and np.isfinite(f).all() and (f > 0).all()):
        raise ValueError("rv и f должны быть конечными и > 0")
    grp = gruppy(date, tp, iskl, kontrol)
    m, n = np.ones(len(rv)), np.zeros(len(rv), int)
    if not len(rv):
        return dict(F=f, m=m, n=n, grp=grp)
    r = np.minimum(rv / f, USECHENIE)
    utp = np.unique(tp)
    kt = np.searchsorted(utp, tp)
    c = S.chislo_izvestnyh(utp, date)  # число известных дат цели на дату строки
    lo = np.maximum(c - okno, 0)
    CS, CN = {}, {}
    for g in range(1, 6):
        z = grp == g
        CS[g] = np.concatenate([[0.0], np.cumsum(np.bincount(kt[z], weights=r[z], minlength=len(utp)))])
        CN[g] = np.concatenate([[0], np.cumsum(np.bincount(kt[z], minlength=len(utp)))])
    for g in range(1, 6):
        i = np.flatnonzero(grp == g)
        if not len(i):
            continue
        sa = sum(CS[x][c[i]] - CS[x][lo[i]] for x in CS)
        na = sum(CN[x][c[i]] - CN[x][lo[i]] for x in CN)
        sg, ng = CS[g][c[i]] - CS[g][lo[i]], CN[g][c[i]] - CN[g][lo[i]]
        with np.errstate(invalid="ignore", divide="ignore"):
            mg = np.where((ng > 0) & (na > 0), normirovka(sg / np.maximum(ng, 1), sa / np.maximum(na, 1)), 1.0)
        m[i], n[i] = 1.0 + ng / (ng + k) * (mg - 1.0), ng
    return dict(F=f * m, m=m, n=n, grp=grp)
