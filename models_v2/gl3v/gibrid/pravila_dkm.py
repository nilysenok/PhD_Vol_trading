"""Слой ДКм (Z28, карточка К19, часть Б): ДКб (К18, `pravila_dkb`) со стягиванием n_i/(n_i + 5) вместо n_i/(n_i + 10) (GATES_Z28, чтение 5).

Прогноз строки гэпа бумаги i — m·Э⁰ + c_i·g², c_i = c + n_i/(n_i + 5)·(ĉ_i − c); n_i < 5 — c_i = c; ĉ_i — минимум QLIKE по c ∈ [0, 20] по известным строкам гэпа бумаги (tp ≤ d₀ первого торгового дня месяца), горизонты h1 и h5 (на h22 пуст).
n_i и ĉ_i берутся из таблицы ДКб (`pravila_dkb.tablica_c`, оценка не меняется) — меняется только формула c_i. Контроль: коэффициенты месяца переставлены между бумагами по кругу.
Мутации — функции-крючки: `styanut_m` ((в) — стягивание n/(n + 30)), `pravila_dkb.izvestnye_b` ((а) — оценка со строками tp > d₀).
"""
from __future__ import annotations

import numpy as np

from . import krug7_g7 as G7, pravila_dk as DK, pravila_dkb as DKB

K_STYAG_M = 5


def styanut_m(c: float, c_hat: float, n: int) -> float:
    """c_i = c + n/(n + 5)·(ĉ − c); n < 5 — c (мутация (в) — n/(n + 30))."""
    return float(c) if n < DKB.MIN_STROK_B else float(c + n / (n + K_STYAG_M) * (c_hat - c))


def koef_po_bumagam_m(date, tp, F0, g2, rv, strok, tid, c_row, perest: int = 0) -> dict:
    """c_i по строкам (`c`) и таблица месяцев × бумаг (`tab`, столбец `c_i` — ДКм, `c_i_dkb` — ДКб). `perest` > 0 — контроль (коэффициенты переставлены между бумагами по кругу)."""
    C, mes, d0, tab = DKB.tablica_c(date, tp, F0, g2, rv, strok, tid, c_row)
    tab = tab.rename(columns={"c_i": "c_i_dkb"})
    tab["c_i"] = [styanut_m(c, ch, int(n)) if n > 0 else float(c) for c, ch, n in zip(tab["c"], tab["c_hat"], tab["n_i"])]
    C = tab["c_i"].to_numpy(float).reshape(C.shape)  # строки таблицы: месяц, внутри — бумага
    if perest:
        C = np.roll(C, -perest, axis=1)
    return dict(c=C[np.searchsorted(mes, d0), np.asarray(tid, int)], tab=tab)


def cepochka_dkm(E, E0, c: dict, perest: int = 0) -> tuple:
    """Цепочка слоёв выходных сессий и дивидендного слагаемого с ДКм: (прогноз, составляющие `v_*`, `dk_c` — общий c, `dkm_c` — c_i, таблица месяцев × бумаг)."""
    _, ex = G7.cepochka7(E, E0, c, 1, 1)
    tid, date, tp, rv = c["a"]
    k = koef_po_bumagam_m(date, tp, ex["v_m"] * np.asarray(E0, float), c["g2"], rv, c["gap"] == 1, tid, ex["dk_c"], perest)
    return DK.primenit(ex["v_m"], E, E0, c["g2"], c["gap"], k["c"]), ex | dict(dkm_c=k["c"]), k["tab"]
