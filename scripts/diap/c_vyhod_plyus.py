"""Ц65а: поле `vyhod_plyus` — закрепление плюса утром (C_KONTRAKT_DOP9.md).

Шаг 1в `c_posle` (после `vyhod_rost`, до `predel_nochi`): у длинного отрезка позиции, открытого в прошлые дни и закрытого по причине `vremya`
в утренние часы (исполнение до 12:00) дня выхода, решение о выходе — на закрытии первого бара бумаги этого дня с началом в [`s`, `do`),
после которого есть ещё бар до исполнения выхода ядра, если ln(close бара / close последнего бара бумаги в день входа) ≥ `porog_pct` / 100.
Исполнение — по открытию следующего бара. Решение на баре t знает только close баров ≤ t. Код причины — `plyus`; нет такого бара — выход
ядра без изменений.
"""
from __future__ import annotations

import numpy as np

VREMYA, PLYUS = 1, 10  # индексы c_ispolnenie.PRICHINY_VSE
POLDEN = 720  # выход по ядру в 12:00 и позже (не утренний) не трогается


def _otrezki(poz):
    nz = poz != 0.0
    pred = np.concatenate([[False], nz[:-1]])
    sled = np.concatenate([nz[1:], [False]])
    return np.flatnonzero(nz & ~pred), np.flatnonzero(nz & ~sled)


def _reshenie(mn, c, a, e, ref, s, do, porog):
    """Первый бар решения j ∈ [a, e − 1] (следующий бар j + 1 ≤ e — раньше исполнения выхода ядра на баре e + 1) с началом в [s, do)
    и ln(c[j] / c[ref]) ≥ porog; None — такого бара нет."""
    for j in range(a, e):
        if s <= mn[j] < do and np.log(c[j] / c[ref]) >= porog:
            return j
    return None


def primenit(b, poz, kod, vp):
    """`b` — бары бумаги (`vremya`, `den`, `close`), `poz`, `kod` — позиции и коды причин на барах решения,
    `vp` — {"porog_pct": число ≥ 0, "s": "ЧЧ:ММ", "do": "ЧЧ:ММ"} → (новая poz, новый kod)."""
    s_mn, do_mn = (int(vp[k][:2]) * 60 + int(vp[k][3:]) for k in ("s", "do"))
    porog = float(vp["porog_pct"]) / 100.0
    vremya = b["vremya"]
    mn = (vremya.dt.hour * 60 + vremya.dt.minute).to_numpy()
    den = b["den"].to_numpy()
    c = b["close"].to_numpy(np.float64)
    n, nov, kod_n = len(poz), poz.copy(), kod.copy()
    for s, e in zip(*_otrezki(poz)):
        if poz[s] <= 0.0 or e + 1 >= n or kod[e] != VREMYA or den[e + 1] == den[s] or mn[e + 1] >= POLDEN:
            continue
        a = int(np.searchsorted(den, den[e + 1], "left"))
        ref = int(np.searchsorted(den, den[s], "right")) - 1  # последний бар бумаги в день входа (день первого бара отрезка)
        j = _reshenie(mn, c, a, e, ref, s_mn, do_mn, porog)
        if j is None:
            continue
        nov[j + 1:e + 1] = 0.0
        kod_n[e] = 0
        kod_n[j] = PLYUS
    return nov, kod_n


if __name__ == "__main__":
    import pandas as pd
    t = pd.to_datetime(["2021-03-01 18:30", "2021-03-02 10:00", "2021-03-02 10:10", "2021-03-02 10:20", "2021-03-02 10:30"])
    bb = pd.DataFrame({"vremya": t, "den": t.normalize(), "close": [100.0, 99.0, 100.2, 100.0, 100.0]})
    p0 = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    k0 = np.array([0, 0, 0, VREMYA, 0], np.int8)
    vp = {"porog_pct": 0.1, "s": "10:00", "do": "10:20"}
    p1, k1 = primenit(bb, p0, k0, vp)  # 10:00 — минус, 10:10 — +0,2 % ≥ 0,1 %: решение на 10:10, позиция 0 с бара 10:20
    assert list(p1) == [1.0, 1.0, 1.0, 0.0, 0.0] and k1[2] == PLYUS and k1[3] == 0, (p1, k1)
    p2, k2 = primenit(bb, p0, k0, {**vp, "porog_pct": 0.3})  # порог не достигнут — выход ядра
    assert list(p2) == list(p0) and k2[3] == VREMYA
    print("c_vyhod_plyus: самопроверка пройдена")
