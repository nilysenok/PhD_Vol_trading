"""Ц43а, ДОП8: ряд сигнала S5 `ryad_signala` — цена бумаги относительно индекса остальных бумаг рынка (C_KONTRAKT_DOP8.md).

ryady(rynok, sdvig) -> {бумага: x} — x_t = ln close_t − I(τ_t) на барах бумаги; I — накопленная по сетке сумма среднего ln-изменения
закрытий остальных бумаг (изменение — от прошлого бара той же бумаги, в том числе через ночь; без бара в момент — не входит).
sobytiya(bary, op, x, iur) -> (napr, sila, i_urovnya) — пробой уровней Pivot ряда x: x[t−1] ≤ X[t] < x[t], сила x − X.
Только данные баров с началом ≤ τ_t: заглядывания нет. Данных не читает; кэш — по хэшу закрытий (порча баров промахивается).
"""
from __future__ import annotations

import hashlib
import warnings

import numpy as np
import pandas as pd

from c_urovni_dop import NAZVANIYA, _po_klassike, hlc_proshlogo

_KESH: dict = {}  # хэш закрытий и сетки -> матрица уровней индекса (баров сетки × бумаг); не больше двух записей
_MAKS_KESH = 2


def _izmeneniya(rynok: dict) -> np.ndarray:
    """Rm[i, j] — ln(close_j[k] / close_j[k−1]) на баре k бумаги j с индексом сетки i; NaN — у бумаги нет бара (у первого бара — тоже)."""
    bumagi = list(rynok["bumagi"])
    rm = np.full((len(rynok["setka"]), len(bumagi)), np.nan)
    for j, t in enumerate(bumagi):
        b = rynok["bary"][t]
        c = b["close"].to_numpy(np.float64)
        rm[b["i_setki"].to_numpy(np.int64), j] = np.concatenate([[np.nan], np.diff(np.log(c))])
    return rm


def _urovni_indeksa(rm: np.ndarray) -> np.ndarray:
    """L[i, j] — накопленный по сетке (моменты ≤ i) индекс остальных бумаг для бумаги j: среднее по бумагам кроме j с баром в момент; нет — 0."""
    n = rm.shape[1]
    res = np.empty_like(rm)
    for j in range(n):
        ostalnye = [k for k in range(n) if k != j]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)  # все NaN в строке -> NaN -> 0 (бара нет ни у одной)
            m = np.nanmean(rm[:, ostalnye], axis=1)
        res[:, j] = np.cumsum(np.nan_to_num(m, nan=0.0))
    return res


def _klyuch(rynok: dict) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(str(len(rynok["setka"])).encode())
    for t in rynok["bumagi"]:
        b = rynok["bary"][t]
        h.update(t.encode())
        h.update(np.ascontiguousarray(b["close"].to_numpy(np.float64)).tobytes())
        h.update(np.ascontiguousarray(b["i_setki"].to_numpy(np.int64)).tobytes())
    return h.hexdigest()


def ryady(rynok: dict, sdvig: int) -> dict:
    """Ряды x всех бумаг рынка. `sdvig` 0 — индекс по моменту начала бара τ_t, 1 — по моменту на один шаг сетки раньше."""
    kl = _klyuch(rynok)
    if kl not in _KESH:
        while len(_KESH) >= _MAKS_KESH:
            _KESH.pop(next(iter(_KESH)))
        _KESH[kl] = _urovni_indeksa(_izmeneniya(rynok))
    lv = _KESH[kl]
    if sdvig == 1:
        lv = np.vstack([np.zeros((1, lv.shape[1])), lv[:-1]])
    elif sdvig != 0:
        raise ValueError(f"ryad_signala: sdvig 0 или 1, получено {sdvig!r}")
    res = {}
    for j, t in enumerate(rynok["bumagi"]):
        b = rynok["bary"][t]
        res[t] = np.log(b["close"].to_numpy(np.float64)) - lv[b["i_setki"].to_numpy(np.int64), j]
    return res


def urovni_ryada(bary: pd.DataFrame, x: np.ndarray) -> np.ndarray:
    """Матрица (баров, 7) уровней S3…R3 по H, L, C ряда x предыдущего торгового дня бумаги (классические формулы; первый день — NaN)."""
    kadr = pd.DataFrame({"den": bary["den"].to_numpy(), "high": x, "low": x, "close": x})
    H, L, C = hlc_proshlogo(kadr, "den")
    with np.errstate(invalid="ignore"):
        P = (H + L + C) / 3.0
        u = _po_klassike(H, L, P)
    u["P"] = P
    return np.column_stack([u[k] for k in NAZVANIYA])


def sobytiya(bary: pd.DataFrame, op: dict, x: np.ndarray, iur: dict):
    """Длинные события пробоя выбранных уровней `op["urovni"]` ряда x; на баре несколько — наибольшая сила x − X (равенство — первый
    уровень по порядку i_urovnya). Возврат — как у `c_signaly._sobytiya_s5`: (napr, sila, i_urovnya)."""
    m = urovni_ryada(bary, x)
    pc = np.concatenate([[np.nan], x[:-1]])
    luchshaya, nomer = np.full(len(x), -1.0), np.full(len(x), -1, dtype=np.int64)
    for imya in sorted(op["urovni"], key=iur.__getitem__):
        X = m[:, NAZVANIYA.index(imya)]
        with np.errstate(invalid="ignore"):
            sobytie = (pc <= X) & (X < x)  # NaN в X, pc или x — события нет
            sila = np.where(sobytie, x - X, -1.0)
        luchshe = sila > luchshaya
        luchshaya, nomer = np.where(luchshe, sila, luchshaya), np.where(luchshe, iur[imya], nomer)
    napr = (luchshaya >= 0).astype(np.int64)
    return napr, np.where(napr == 1, luchshaya, 0.0), np.where(napr == 1, nomer, -1)


if __name__ == "__main__":
    t = pd.date_range("2021-03-01 10:00", periods=3, freq="10min")
    ryn = {"bumagi": ["A", "B"], "setka": list(t), "bary": {
        "A": pd.DataFrame({"close": [100.0, 101.0, 102.0], "i_setki": [0, 1, 2]}),
        "B": pd.DataFrame({"close": [50.0, 50.0, 55.0], "i_setki": [0, 1, 2]})}}
    r = ryady(ryn, 0)  # индекс A — изменения B: 0, 0, ln 1,1; индекс B — изменения A
    assert np.allclose(r["A"], np.log([100.0, 101.0, 102.0]) - np.array([0, 0, np.log(1.1)]))
    assert np.allclose(ryady(ryn, 1)["A"], np.log([100.0, 101.0, 102.0]) - np.array([0, 0, 0]))
    print("c_ryad_signala: самопроверка пройдена")
