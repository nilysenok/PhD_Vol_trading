"""Слои Пу и Осу (Z28, карточка К19, часть Б): слои Пс (К15) и Ос (К17) с усечённой оценкой множителя ячейки.

Определения состояний — прежние (`pravila_ps`: скачок бумаги rv ≥ 4·f ряда h1 Г7д, ячейки 0 / 1–5 / 6–22; `pravila_os`: общий скачок — не менее 5 бумаг, до 252 известных дат слой не действует). Отличие одно — оценка множителя ячейки (GATES_Z28, чтения 2–4):
на первую дату месяца d₀ значения r = rv/Э⁰ известных строк (tp ≤ d₀) выше расширяющегося квантиля 0,95 — по ВСЕМ известным на d₀ строкам горизонта, где слой оценивается и применяется (без строк гэпа и ячеек выходных сессий, любая ячейка, все бумаги вместе) —
заменяются этим квантилем до усреднения; дальше как в слое В: среднее по бумаге, среднее по бумагам с известными строками, стягивание 1 + n/(n + 30)·(m − 1), n — число известных строк ячейки (без усечения числа). Множитель умножает Э⁰ и Э (g² не трогается).
Мутации — функции-крючки: `chislo_dlya_kvantilya` ((а) — квантиль по всей выборке), `urezat` ((б) — усечения нет), `pravila_ps.data_ocenki` ((г) — оценка со строками tp > d).
"""
from __future__ import annotations

import numpy as np

from . import hvost as HV, pravila_l as PL, pravila_m as PM, pravila_ps as PPS, pravila_v as V, smes as S

KVANTIL = 0.95


def chislo_dlya_kvantilya(tp_sorted, d0):
    """Число строк (tp отсортирован), известных на d₀ и входящих в квантиль (мутация (а) — все строки выборки, в том числе с tp > d₀)."""
    return S.chislo_izvestnyh(tp_sorted, d0)


def urezat(r, q):
    """Усечение значений r сверху квантилем q (мутация (б) — без усечения)."""
    return np.minimum(r, q)


def _gruppy(date, idx) -> list:
    """Пары (дата оценки, номера строк `idx` с этой датой)."""
    u, inv = np.unique(date[idx], return_inverse=True)
    o = np.argsort(inv, kind="stable")
    cuts = np.searchsorted(inv[o], np.arange(len(u) + 1))
    return [(u[j], idx[o[cuts[j]:cuts[j + 1]]]) for j in range(len(u))]


def mnozhiteli_u(ti, date, tp, rv, f, yach, maska, k: int = V.K_STYAG) -> dict:
    """Усечённый множитель ячеек на строку: `m`, число известных строк ячейки `n`, квантиль на дату оценки `q` (nan — вне ячеек). `date` — дата оценки строки (постоянна в месяце); `maska` — строки, входящие в квантиль (оценка и применение слоя)."""
    ti, rv, f, yach, maska = (np.asarray(x) for x in (ti, rv, f, yach, maska))
    date, tp = np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]")
    if not ((rv > 0).all() and (f > 0).all() and np.isfinite(rv).all() and np.isfinite(f).all()):
        raise ValueError("rv и f должны быть конечными и > 0")
    nt = int(ti.max()) + 1 if len(ti) else 0
    r = rv / f
    m, nz, qq = np.ones(len(rv)), np.zeros(len(rv), int), np.full(len(rv), np.nan)
    ia = np.flatnonzero(maska)
    oa = ia[np.argsort(tp[ia], kind="stable")]
    tpa, kv = tp[oa], {}
    for c in (1, 2, 3):
        idx = np.flatnonzero(yach == c)
        if not len(idx):
            continue
        o = idx[np.argsort(tp[idx], kind="stable")]
        for d0, rows in _gruppy(date, idx):
            if d0 not in kv:  # квантиль — один на дату оценки
                na = int(chislo_dlya_kvantilya(tpa, d0))
                kv[d0] = float(np.quantile(r[oa[:na]], KVANTIL)) if na else float("nan")  # известных строк нет — и ячейка пуста
            q = kv[d0]
            kn = o[: int(S.chislo_izvestnyh(tp[o], d0))]
            N = np.bincount(ti[kn], minlength=nt).astype(float)
            Ss = np.bincount(ti[kn], weights=urezat(r[kn], np.inf if np.isnan(q) else q), minlength=nt)
            akt = N > 0
            sred = float((Ss[akt] / N[akt]).mean()) if akt.any() else 1.0
            n = float(N.sum())
            m[rows], nz[rows], qq[rows] = 1.0 + n / (n + k) * (sred - 1.0), int(n), q
    return dict(m=m, n=nz, q=qq)


def sloj_yacheek_u(date, tp, rv, tid, E, E0, yach, gap, ex) -> dict:
    """Усечённый множитель ячеек на строках: Э*, Э⁰*, `m`, `n`, `q`, ячейка с учётом исключений и `m0` — тот же множитель без усечения (слой В, для сравнения «до / после»). Оценка по строкам tp ≤ d₀ месяца."""
    E, E0, tid, yach = np.asarray(E, float), np.asarray(E0, float), np.asarray(tid), np.asarray(yach)
    PL.proverit(rv, E)
    PL.proverit(rv, E0)
    PM.proverit_poryadok(date, tid)
    D, dj, _ = PL.kalendar(date, tp)
    maska = PPS.maska_primeneniya(gap, ex)
    yach = np.where(maska, yach, 0)
    d0 = PPS.data_ocenki(D)[dj]
    L = mnozhiteli_u(tid, d0, tp, rv, E0, yach, maska)
    m0, _ = V.mnozhiteli(tid, d0, tp, rv, E0, yach)
    return dict(E=E * L["m"], E0=E0 * L["m"], m=L["m"], n=L["n"], q=L["q"], m0=m0, yach=yach)


def sloj_pu(date, tp, rv, tid, E, E0, yach, gap, ex) -> dict:
    """Пу: Пс с усечённой оценкой (`yach` — ячейки `pravila_ps.yach_ps`)."""
    return sloj_yacheek_u(date, tp, rv, tid, E, E0, yach, gap, ex)


def sloj_osu(date, tp, rv, tid, E, E0, yach, gap, ex, nk) -> dict:
    """Осу: Ос с усечённой оценкой; до 252 известных дат (`nk` — число известных дат на строку) множитель — единица (`m0` — тоже)."""
    L = sloj_yacheek_u(date, tp, rv, tid, E, E0, yach, gap, ex)
    dej = HV.dejstvuet(nk)
    m, m0 = np.where(dej, L["m"], 1.0), np.where(dej, L["m0"], 1.0)
    return L | dict(E=np.asarray(E, float) * m, E0=np.asarray(E0, float) * m, m=m, m0=m0)
