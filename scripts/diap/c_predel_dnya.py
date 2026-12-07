"""Ц13г: предел убытка на день по всем позициям варианта (C_KONTRAKT_DOP4.md, раздел 4; шаг 5 порядка `c_posle`).

primenit(rynok, poz, kod, porog_pct, razmer) -> (poz, kod) — копии; исходные массивы не меняются.
Результат дня D к моменту τ сетки: S_D(τ) = Σ_i Σ nb_i[t] / 17 / razmer по барам дня с `i_setki ≤ τ`; nb_i — net бара бумаги на итоговой
позиции (разрыв от закрытия прошлого бара, тело, комиссия 0,0005·|Δpoz|, дивиденд отсечки — `c_ispolnenie._net_bar`). Первый τ* с
S_D(τ*) ≤ −porog_pct/100 (решение на закрытии бара): у каждой бумаги обнуляются бары дня с `i_setki > τ*` (закрытие по открытию её
следующего бара, новых входов нет) и продолжение каждого отрезка, идущего через конец дня D, до конца отрезка (повторного входа нет).
Дни — по порядку: следующий день считается по уже урезанным позициям. Код причины `predel_dnya` (8) ставится на бар перед первым
обнулённым баром живого отрезка; прежний код конца отрезка снимается, у целиком снятого отрезка коды снимаются. Шаг только уменьшает |poz|.
Порог — в % капитала при razmer = 1: деление на `razmer` (net линеен по позиции; двойник с другим размером срабатывает в те же моменты).
Модуль `c_ispolnenie` берётся через `importlib` (как в `c_dvizhok`).
"""
from __future__ import annotations

import importlib

import numpy as np

PREDEL_DNYA = 8   # код причины: девятая в c_ispolnenie.PRICHINY (добавляет лист в); пока её там нет — число здесь
EPS = 1e-12       # допуск на равенство «ровно −X» (шум float); сдвигает порог не более чем на 1e-12 капитала


def _mod(imya: str):
    return importlib.import_module(imya)


def _dannye(rynok, isp):
    """По бумаге: массивы баров и границы дней `nach[d]:nach[d+1]` (i_dnya упорядочен)."""
    nd = len(rynok["dni"])
    d = {}
    for t in rynok["bumagi"]:
        b = rynok["bary"][t]
        div = isp._div(b)
        d[t] = (b["open"].to_numpy(np.float64), b["close"].to_numpy(np.float64), div, b["i_setki"].to_numpy(),
                np.searchsorted(b["i_dnya"].to_numpy(), np.arange(nd + 1)))
    return d


def _nb_dnya(isp, dt, p, s, e):
    """net бара бумаги по барам [s, e) на позиции `p`: бар s берёт позицию и закрытие предыдущего бара."""
    o, c, div, _, _ = dt
    a = max(s - 1, 0)
    g, dp, _ = isp._net_bar(o[a:e], c[a:e], p[a:e], 0.0, None if div is None else div[a:e])
    return (g - isp.KOMISSIYA * dp)[s - a:]


def _moment_srabatyvaniya(isp, dannye, poz, d, porog, razmer):
    """τ* — первый момент сетки дня `d` с S_D ≤ −porog; нет — None."""
    momenty, znach = [], []
    for t, dt in dannye.items():
        s, e = int(dt[4][d]), int(dt[4][d + 1])
        if e > s and poz[t][max(s - 1, 0):e].any():
            momenty.append(dt[3][s:e])
            znach.append(_nb_dnya(isp, dt, poz[t], s, e))
    if not momenty:
        return None
    uniq, obr = np.unique(np.concatenate(momenty), return_inverse=True)
    summa = np.cumsum(np.bincount(obr, weights=np.concatenate(znach), minlength=len(uniq))) / isp.N_BUMAG / razmer
    srab = np.flatnonzero(summa <= -porog + EPS)
    return int(uniq[srab[0]]) if len(srab) else None


def _rezat(p, k, f, e):
    """Бумага: обнулить бары [f, e) дня и продолжение отрезка, идущего через конец дня (p[e−1] ≠ 0 и p[e] ≠ 0), до его конца;
    коды — по правилам модуля."""
    n = len(p)
    kon = e
    if e < n and p[e - 1] != 0.0 and p[e] != 0.0:
        nol = np.flatnonzero(p[e:] == 0.0)
        kon = e + int(nol[0]) if len(nol) else n
    zhiv = f > 0 and p[f - 1] != 0.0 and f < n and p[f] != 0.0   # отрезок живёт до f−1 и обрезается с f
    if kon > f:
        p[f:kon] = 0.0
        k[f:kon] = 0
    if zhiv:
        k[f - 1] = PREDEL_DNYA


def primenit(rynok: dict, poz: dict, kod: dict, porog_pct: float, razmer: float):
    """Шаг «предел убытка дня» → (poz, kod) по бумагам; `poz` — итоговые позиции (с размером), `kod` — коды причин по барам решения."""
    isp = _mod("c_ispolnenie")
    poz = {t: np.array(p, dtype=np.float64) for t, p in poz.items()}
    kod = {t: np.array(k, copy=True) for t, k in kod.items()}
    dannye = _dannye(rynok, isp)
    porog = porog_pct / 100.0
    for d in range(len(rynok["dni"])):
        tau = _moment_srabatyvaniya(isp, dannye, poz, d, porog, razmer)
        if tau is None:
            continue
        for t, dt in dannye.items():
            s, e = int(dt[4][d]), int(dt[4][d + 1])
            f = s + int(np.searchsorted(dt[3][s:e], tau, side="right"))
            _rezat(poz[t], kod[t], f, e)
    return poz, kod


if __name__ == "__main__":
    import pandas as pd
    vr = pd.to_datetime(["2021-03-01 10:00", "2021-03-01 11:00", "2021-03-02 10:00"])
    b = pd.DataFrame({"vremya": vr, "den": vr.normalize(), "open": [100.0, 90.0, 90.0], "close": [90.0, 90.0, 90.0],
                      "i_setki": [0, 1, 2], "i_dnya": [0, 0, 1]})
    r = {"bumagi": ["A"], "bary": {"A": b}, "dni": pd.DatetimeIndex(sorted(set(b["den"])))}
    p, k = primenit(r, {"A": np.array([1.0, 1.0, 1.0])}, {"A": np.array([0, 0, 1], np.int8)}, 0.5, 1.0)
    assert list(p["A"]) == [1.0, 0.0, 0.0] and list(k["A"]) == [PREDEL_DNYA, 0, 0], (p, k)
    print("ok")
