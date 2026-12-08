"""Ц17в: отбор бумаг по прошлому результату `otbor_bumag` (C_KONTRAKT_DOP5.md, раздел 2). Чистые функции; `normalizovat` не зовётся.

bumazhnoe(op) -> dict: описание «бумажного прогона» B(op) — тот же вариант без полей, связывающих бумаги между собой.
dopusk(net, dni, ob) -> (maska, tablica): maska — bool день K × бумага; tablica — period_s, ticker, summa, dopushchena.
Допуск периода зависит только от net дней строго раньше его первого календарного дня P0 (причинность — по построению).
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

_SHAG = {"mesyac": 1, "kvartal": 3, "polgoda": 6}
_SNYAT = ("otbor_bumag", "predel_nochi", "predel_ubytka_dnya_pct", "ves_atr")


def bumazhnoe(op):
    """Описание B(op): без otbor_bumag, predel_nochi, predel_ubytka_dnya_pct, ves_atr; top_n = null у базы и второго правила;
    ves = "1/17"; razmer = 1.0. Остальное (vtoroe, vhod_s, vyhod_okno, stop_pct, chast_vyhod, vyhod_rost, vyhod_plyus, tf_sobytij, ...) остаётся."""
    b = copy.deepcopy(op)
    for k in _SNYAT:
        b.pop(k, None)
    b["top_n"] = None
    b["ves"] = "1/17"
    b["razmer"] = 1.0
    vt = b.get("vtoroe")
    if isinstance(vt, dict) and isinstance(vt.get("opisanie"), dict):
        vt["opisanie"].pop("top_n", None)
    return b


def _nachalo_perioda(dni, shag):
    """Первый календарный день периода для каждого дня K (np.datetime64[D])."""
    w = _SHAG[shag]
    god, mes = dni.year.to_numpy(), dni.month.to_numpy()
    m0 = ((mes - 1) // w) * w + 1
    return pd.DatetimeIndex(pd.to_datetime({"year": god, "month": m0, "day": 1}))


def _dopusk_perioda(S, imena, ob, malo):
    """bool по бумагам (в порядке imena) для одного периода; S — суммы."""
    if malo:
        return np.ones(len(imena), dtype=bool)
    if ob.get("top_k") is not None:
        poryadok = sorted(range(len(imena)), key=lambda i: (-S[i], imena[i]))  # равенство сумм — по алфавиту
        ok = np.zeros(len(imena), dtype=bool)
        ok[poryadok[: int(ob["top_k"])]] = True
        return ok
    return S > float(ob.get("porog", 0.0))  # строго


def dopusk(net, dni, ob):
    """Допуск бумаг по периодам: S_i = Σ net_i(d), A ≤ d < P0, A = P0 − okno_mes календарных месяцев (null — с первого дня K).
    Истории меньше min_mes календарных месяцев (K[0] > P0 − min_mes) — допущены все."""
    K = pd.DatetimeIndex(dni)
    imena = list(net.columns)
    v = np.nan_to_num(net.reindex(index=K).to_numpy(dtype=float), nan=0.0)
    cs = np.vstack([np.zeros((1, v.shape[1])), np.cumsum(v, axis=0)])  # cs[k] = сумма первых k дней K
    p0_dnya = _nachalo_perioda(K, ob["shag"])
    maska = np.zeros(v.shape, dtype=bool)
    stroki = []
    for p0 in pd.DatetimeIndex(p0_dnya.unique()):
        malo = K[0] > p0 - pd.DateOffset(months=int(ob.get("min_mes", 6)))
        okno = ob.get("okno_mes")
        a = K[0] if okno is None else p0 - pd.DateOffset(months=int(okno))
        S = cs[K.searchsorted(p0, side="left")] - cs[K.searchsorted(a, side="left")]
        ok = _dopusk_perioda(S, imena, ob, malo)
        maska[(p0_dnya == p0)] = ok
        stroki += [(p0, t, float(s), bool(o)) for t, s, o in zip(imena, S, ok)]
    tablica = pd.DataFrame(stroki, columns=["period_s", "ticker", "summa", "dopushchena"])
    return pd.DataFrame(maska, index=K, columns=imena), tablica
