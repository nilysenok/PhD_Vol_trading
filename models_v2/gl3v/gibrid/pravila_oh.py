"""Круг 22 (Z49, карточка К25): огибающая по HAR-J (слои Ох-ш, Ох-н) — тонкая обёртка над слоем Ог (`pravila_og.sloj_og`) с рядом H вместо S; логика Ог не копируется.

H — прогноз закрытой HAR-J того же горизонта на строку (`f_harj` ленты, известен на дату строки); F — Э⁰ основы (как у Ог: ансамбль без g² до слоёв выходных сессий и дивидендного слагаемого). b, x = ln H − ln F − b, τ, поправка dln = max(0, x − τ) — как у Ог (`OG.sloj_og`, `hvost.porog`): b — расширяющееся среднее по строкам всех бумаг с датой ≤ d, τ — квантиль 95 % x строк с датой строго раньше d.
Ох-ш: поправка применяется только на дату с общерыночной широтой хвоста x не меньше 0,5 (`pravila_shir.usl_shirina`, порог `SH.POROG`). Ох-н: поправка применяется к строке, если x > τ и оба прогноза деревьев (`f_lgbm`, `f_xgb` строки)
не ниже своего 99-го процентиля по собственным прошлым прогнозам этой бумаги (строки бумаги с датой СТРОГО раньше d, `numpy.quantile` с линейной интерполяцией, расширяющееся окно; процентиль определён только при ≥ 252 прошлых строках бумаги, до этого условие не выполняется).
Оба условия сразу — объединение (ИЛИ), поправка один раз. Контроль: ln H сдвинут на 250 строк внутри бумаги (`sdvig`), b, x, τ и широта — по сдвинутому ряду; прогнозы деревьев — настоящие.
Мутации — функции-крючки: `protsentil_proshlyj` ((а) — процентиль по всей выборке бумаги, включая будущее), `stolbec_h` ((г) — H другого горизонта); (б) — `pravila_shir.POROG` = 0, (в) — `hvost.konec_proshlogo`, `pravila_kr.nakopitelnoe_srednee`.
"""
from __future__ import annotations

import bisect

import numpy as np

from . import pravila_l as PL, pravila_m as PM, pravila_og as OG, pravila_shir as SH

Q_NAS, MIN_PROSHLYH = 0.99, 252
USLOVIYA = {"sh": "широта", "n": "насыщение деревьев"}
DEREVYA = ("f_lgbm", "f_xgb")


def stolbec_h(h: int) -> str:
    """Столбец ленты с H — прогнозом HAR-J горизонта h (мутация (г) — HAR-J другого горизонта, `f_h{k}_harj`)."""
    return "f_harj"


def ln_h(df, h: int) -> np.ndarray:
    """ln H по строкам ленты горизонта h; ряд должен быть конечным и > 0."""
    H = df[stolbec_h(h)].to_numpy(float)
    if not (np.isfinite(H).all() and (H > 0).all()):
        raise ValueError("ряд H должен быть конечным и > 0")
    return np.log(H)


def kvantil_otsortirovannyj(s, q: float) -> float:
    """Квантиль уровня q отсортированного списка — как `numpy.quantile` (линейная интерполяция, та же формула `lerp`)."""
    pos = q * (len(s) - 1)
    lo = int(pos)
    a, b = s[lo], s[min(lo + 1, len(s) - 1)]
    t = pos - lo
    return a + (b - a) * t if t < 0.5 else b - (b - a) * (1.0 - t)


def protsentil_proshlyj(x, tid, q: float = Q_NAS, min_n: int = MIN_PROSHLYH) -> np.ndarray:
    """Процентиль уровня q собственных прошлых значений бумаги по строкам: значения строк этой бумаги с датой строго раньше даты строки (строки идут по бумаге и дате); NaN, пока прошлых строк меньше `min_n`.
    Мутация (а) — процентиль по всем строкам бумаги, включая будущие."""
    x, tid = np.asarray(x, float), np.asarray(tid)
    out = np.full(len(x), np.nan)
    for t in np.unique(tid):
        s = []
        for k, i in enumerate(np.flatnonzero(tid == t)):
            if k >= min_n:
                out[i] = kvantil_otsortirovannyj(s, q)
            bisect.insort(s, x[i])
    return out


def nasyshchenie(tid, f_lgbm, f_xgb) -> tuple:
    """(насыщение по строкам, процентиль LightGBM, процентиль XGBoost): оба прогноза не ниже своего 99-го процентиля собственных прошлых прогнозов бумаги; процентиль не определён — условие не выполнено."""
    pl, px = protsentil_proshlyj(f_lgbm, tid), protsentil_proshlyj(f_xgb, tid)
    return (np.asarray(f_lgbm, float) >= pl) & (np.asarray(f_xgb, float) >= px), pl, px


def sloj_oh(date, tp, rv, tid, E, E0, lnH, f_lgbm, f_xgb, usloviya=("sh",), sdvig: int = 0) -> dict:
    """Огибающая по HAR-J на строках (по бумаге и дате): Э*, Э⁰*, x, τ, поправка `dln` (там, где условие выполнено), `srab` (dln > 0), `srab_og` (x > τ), `dln_og` (поправка без условия), `shirina` (Шˣ даты строки), `nas`, процентили деревьев.
    `usloviya` ⊆ {"sh", "n"}: пусто — без условия; оба — объединение (ИЛИ). `sdvig` > 0 — контроль (ln H сдвинут по бумагам)."""
    unk = set(usloviya) - set(USLOVIYA)
    if unk:
        raise ValueError(f"неизвестные условия {sorted(unk)}")
    og = OG.sloj_og(date, tp, rv, tid, E, E0, lnH, sdvig)
    PM.proverit_poryadok(date, tid)
    D, dj, _ = PL.kalendar(date, tp)
    srab, tid = np.asarray(og["srab"], bool), np.asarray(tid)
    ush, sh = SH.usl_shirina(srab, dj, tid, len(D))
    nas, pl, px = nasyshchenie(tid, f_lgbm, f_xgb)
    ok = np.ones(len(srab), bool) if not usloviya else (ush if "sh" in usloviya else np.zeros(len(srab), bool)) | (nas if "n" in usloviya else np.zeros(len(srab), bool))
    dln = np.where(ok, og["dln"], 0.0)
    V = OG.vhod_og(E, E0)
    return dict(E=np.asarray(E, float) * np.exp(dln), E0=np.asarray(V, float) * np.exp(dln), x=og["x"], tau=og["tau"], dln=dln, srab=dln > 0, srab_og=srab, dln_og=og["dln"], shirina=sh, nas=nas, p_lgbm=pl, p_xgb=px)
