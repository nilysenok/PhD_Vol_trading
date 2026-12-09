"""Относительный множитель ячейки и слои Псо, Осо, Обо (Z40, карточка К22, часть В).

Множитель ячейки на дату оценки d₀ (первая дата календаря месяца, `pravila_ps.data_ocenki`; постоянен в месяце) = [среднее rv/f по известным строкам ячейки] / [среднее rv/f по всем известным строкам горизонта],
оба — по ОДНИМ И ТЕМ ЖЕ последним 504 известным датам; стягивание к единице 1 + n/(n + 30)·(отношение − 1), n — число строк ячейки в окне. f — Э⁰ (без g²), как у исходных слоёв.
Чтения (до счёта, `GATES_Z40.md`): «все известные строки горизонта» — строки, где слой оценивается и применяется (без гэпа и ячеек выходных сессий; ячейка 0 входит); среднее — по бумагам (равные веса) средних бумаги, как у слоёв Пс, Ос, Об;
«известная дата» — дата календаря ленты, у которой минимальный `tp` ≤ d₀ (`pravila_l.kalendar`); строка входит в оценку, если `tp` ≤ d₀ и её `date` не раньше первой даты окна.
Ячейки и состояния — как у исходных слоёв (`pravila_ps`, `pravila_os`, `pravila_ob`); Осо — до 252 известных дат множитель 1, как у Ос. Множитель умножает Э и Э⁰ (g² не трогается).
Мутации — функции-крючки: `okna` ((а) — знаменатель по всей истории, (б) — числитель и знаменатель по разным окнам), `izvestna` ((в) — строки tp > d₀), `otnoshenie` ((г) — множитель не относительный), `pravila_ps.data_ocenki` ((в) — оценка на конец месяца).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import hvost as HV, pravila_l as PL, pravila_m as PM, pravila_ps as PPS, smes as S

OKNO, K_STYAG = 504, 30


def nachalo_okna(D, nk: int, okno: int = OKNO):
    """Первая дата окна: последние `okno` из первых `nk` известных дат календаря D (меньше известных — все); известных дат нет — None."""
    return D[max(nk - okno, 0)] if nk > 0 else None


def okna(D, nk: int) -> tuple:
    """(первая дата окна числителя, первая дата окна знаменателя): одно окно в 504 известные даты (мутация (а) — знаменатель с первой даты календаря, (б) — знаменатель по окну в 252 даты)."""
    a = nachalo_okna(D, nk)
    return a, a


def izvestna(tp, d0) -> np.ndarray:
    """Строки, известные на дату оценки d₀: цель наступила, tp ≤ d₀ (мутация (в) — все строки выборки)."""
    return np.asarray(tp, "datetime64[ns]") <= d0


def otnoshenie(chisl: float, znam: float) -> float:
    """Отношение среднего ячейки к среднему по горизонту (мутация (г) — знаменателя нет, множитель не относительный)."""
    return chisl / znam


def svertka(ti, r, nt: int) -> tuple:
    """(среднее по бумагам средних rv/f бумаги, число строк): бумаги без строк не входят; строк нет — (nan, 0)."""
    N = np.bincount(ti, minlength=nt).astype(float)
    akt = N > 0
    if not akt.any():
        return float("nan"), 0
    return float((np.bincount(ti, weights=r, minlength=nt)[akt] / N[akt]).mean()), int(N.sum())


def mnozhiteli_otn(ti, date, tp, rv, f, yach, maska, d0, k: int = K_STYAG) -> dict:
    """Относительный множитель ячеек на строку: `m`, число строк ячейки в окне `n`, среднее ячейки `chisl` и горизонта `znam` (nan — вне ячеек).
    ti — номер бумаги, date, tp, d0 — datetime64 (d0 — дата оценки строки, постоянна в месяце), yach — ячейка строки (0 — слой не действует), maska — строки, входящие в знаменатель (оценка и применение слоя)."""
    ti, rv, f, yach, maska = (np.asarray(x) for x in (ti, rv, f, yach, maska))
    date, tp, d0 = (np.asarray(x, "datetime64[ns]") for x in (date, tp, d0))
    if not ((rv > 0).all() and (f > 0).all() and np.isfinite(rv).all() and np.isfinite(f).all()):
        raise ValueError("rv и f должны быть конечными и > 0")
    D, dj = np.unique(date, return_inverse=True)
    ts = np.sort(pd.Series(tp).groupby(dj).min().to_numpy("datetime64[ns]"))
    nt, r = (int(ti.max()) + 1 if len(ti) else 0), rv / f
    m, nz, ch, zn = np.ones(len(rv)), np.zeros(len(rv), int), np.full(len(rv), np.nan), np.full(len(rv), np.nan)
    for d in np.unique(d0[yach > 0]):
        a_ch, a_zn = okna(D, int(S.chislo_izvestnyh(ts, d)))
        if a_ch is None:
            continue
        izv = izvestna(tp, d)
        den = svertka(ti[maska & izv & (date >= a_zn)], r[maska & izv & (date >= a_zn)], nt)[0]
        for c in np.unique(yach[(d0 == d) & (yach > 0)]):
            sel = izv & (yach == c) & (date >= a_ch)
            num, n = svertka(ti[sel], r[sel], nt)
            rows = (d0 == d) & (yach == c)
            if n and den == den:
                m[rows] = 1.0 + n / (n + k) * (otnoshenie(num, den) - 1.0)
                nz[rows], ch[rows], zn[rows] = n, num, den
    return dict(m=m, n=nz, chisl=ch, znam=zn)


def sloj_otn(date, tp, rv, tid, E, E0, yach, gap, ex, nk=None) -> dict:
    """Относительный множитель на строках (по бумаге и дате): Э*, Э⁰*, `m`, `n`, `chisl`, `znam`, ячейка с учётом исключений, `srab` — множитель ≠ 1. `nk` — число известных дат на строку: задано — до 252 дат множитель 1 (Осо)."""
    E, E0, tid, yach = np.asarray(E, float), np.asarray(E0, float), np.asarray(tid), np.asarray(yach)
    PL.proverit(rv, E)
    PL.proverit(rv, E0)
    PM.proverit_poryadok(date, tid)
    D, dj, _ = PL.kalendar(date, tp)
    maska = PPS.maska_primeneniya(gap, ex)
    yach = np.where(maska, yach, 0)
    L = mnozhiteli_otn(tid, date, tp, rv, E0, yach, maska, PPS.data_ocenki(D)[dj])
    m = L["m"] if nk is None else np.where(HV.dejstvuet(nk), L["m"], 1.0)
    return dict(E=E * m, E0=E0 * m, m=m, n=L["n"], chisl=L["chisl"], znam=L["znam"], yach=yach, srab=m != 1.0)


def sloj_pso(date, tp, rv, tid, E, E0, yach, gap, ex) -> dict:
    """Псо: Пс (`yach` — `pravila_ps.yach_ps`) с относительным множителем."""
    return sloj_otn(date, tp, rv, tid, E, E0, yach, gap, ex)


def sloj_oso(date, tp, rv, tid, E, E0, yach, gap, ex, nk) -> dict:
    """Осо: Ос (`yach` — `pravila_os.yach_os`) с относительным множителем; до 252 известных дат множитель 1."""
    return sloj_otn(date, tp, rv, tid, E, E0, yach, gap, ex, nk)


def sloj_obo(date, tp, rv, tid, E, E0, yach, gap, ex) -> dict:
    """Обо: Об (`yach` — `pravila_ob.yacheiki`) с относительным множителем; правила «до 252 дат» нет."""
    return sloj_otn(date, tp, rv, tid, E, E0, yach, gap, ex)
