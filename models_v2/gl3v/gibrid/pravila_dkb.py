"""Слой ДКб (Z25, карточка К18): коэффициент дивидендного слагаемого по бумагам (h1, h5; на h22 пуст).

Прогноз строки гэпа бумаги i — m·Э⁰ + c_i·g² (как у ДК, `pravila_dk`), c_i = c + n_i/(n_i + 10)·(ĉ_i − c): c — общий коэффициент слоя ДК этого месяца «как есть» (после стягивания к единице), n_i — число известных строк гэпа бумаги (tp ≤ d₀, g² > 0),
ĉ_i — минимум суммы QLIKE по c ∈ [0, 20] по этим строкам (`pravila_dk.ocenka_c`, равные веса); пересчёт на первый торговый день месяца d₀; n_i < 5 — c_i = c.
Контроль: коэффициент бумаги i месяца заменён коэффициентом следующей бумаги по алфавиту (по кругу). Остальная цепочка (ансамбль, слои выходных сессий В4) — `krug7_g7.cepochka7`.
Мутации — функции-крючки: `izvestnye_b` ((а) — оценка со строками tp > d₀), `styanut_b` ((б) — при n_i < 5 берётся ĉ_i, а не c), `gorizonty_dkb` ((е) — слой на h22).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug7_g7 as G7, pravila_dk as DK, smes as S

K_STYAG_B, MIN_STROK_B, GORIZONTY = 10, 5, (1, 5)


def gorizonty_dkb() -> tuple:
    """Горизонты, где слой действует (мутация (е) — все три)."""
    return GORIZONTY


def izvestnye_b(tp_sorted, mes) -> np.ndarray:
    """Число известных строк (tp ≤ d₀) на каждую дату d₀ (мутация (а) — все строки выборки, в том числе с tp > d₀)."""
    return S.chislo_izvestnyh(tp_sorted, mes)


def styanut_b(c: float, c_hat: float, n: int) -> float:
    """c_i = c + n/(n + 10)·(ĉ − c); n < 5 — c (мутация (б) — ĉ при n < 5)."""
    return float(c) if n < MIN_STROK_B else float(c + n / (n + K_STYAG_B) * (c_hat - c))


def tablica_c(date, tp, F0, g2, rv, strok, tid, c_row) -> tuple:
    """Коэффициенты по (месяц, бумага): (C (месяцев, бумаг), d₀ месяцев, таблица строк d₀, бумага, n_i, ĉ_i, c, c_i). `c_row` — общий c по строкам (постоянен в месяце)."""
    date, tp, tid = np.asarray(date, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]"), np.asarray(tid, int)
    F0, g2, rv, c_row = (np.asarray(x, float) for x in (F0, g2, rv, c_row))
    ok = np.asarray(strok, bool) & (g2 > 0)
    if not (np.isfinite(F0[ok]).all() and (F0[ok] > 0).all() and np.isfinite(rv[ok]).all() and (rv[ok] > 0).all()):
        raise ValueError("на строках гэпа Э⁰ и rv должны быть конечными и > 0")
    d0 = DK.nachalo_mesyaca(date)
    mes, pervaya = np.unique(d0, return_index=True)
    cm, nt = c_row[pervaya], int(tid.max()) + 1
    i = np.flatnonzero(ok)
    o = i[np.argsort(tp[i], kind="stable")]
    kn = izvestnye_b(tp[o], mes)
    C, rows = np.repeat(cm[:, None], nt, axis=1), []
    for q in range(len(mes)):
        j = o[: kn[q]]
        for t in range(nt):
            jt = j[tid[j] == t]
            ch = DK.ocenka_c(F0[jt], g2[jt], rv[jt]) if len(jt) else float("nan")
            C[q, t] = styanut_b(cm[q], ch, len(jt)) if len(jt) else cm[q]
            rows.append(dict(d0=pd.Timestamp(mes[q]), bumaga=t, n_i=len(jt), c_hat=ch, c=cm[q], c_i=C[q, t]))
    return C, mes, d0, pd.DataFrame(rows)


def koef_po_bumagam(date, tp, F0, g2, rv, strok, tid, c_row, perest: int = 0) -> dict:
    """c_i по строкам (`c`) и таблица месяцев × бумаг (`tab`). `perest` > 0 — контроль (коэффициенты переставлены между бумагами по кругу)."""
    C, mes, d0, tab = tablica_c(date, tp, F0, g2, rv, strok, tid, c_row)
    if perest:
        C = np.roll(C, -perest, axis=1)
    return dict(c=C[np.searchsorted(mes, d0), np.asarray(tid, int)], tab=tab)


def cepochka_dkb(E, E0, c: dict, perest: int = 0) -> tuple:
    """Цепочка слоёв выходных сессий и дивидендного слагаемого с ДКб: (прогноз, составляющие `v_*`, `dk_c` — общий c, `dkb_c` — c_i, таблица месяцев × бумаг). Без различий в c_i прогноз равен `cepochka7(E, E0, c, 1, 1)`."""
    _, ex = G7.cepochka7(E, E0, c, 1, 1)
    tid, date, tp, rv = c["a"]
    k = koef_po_bumagam(date, tp, ex["v_m"] * np.asarray(E0, float), c["g2"], rv, c["gap"] == 1, tid, ex["dk_c"], perest)
    return DK.primenit(ex["v_m"], E, E0, c["g2"], c["gap"], k["c"]), ex | dict(dkb_c=k["c"]), k["tab"]
