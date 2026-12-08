"""Ц32а: поле `vyhod_rost` — утренний выход по первому растущему бару (C_KONTRAKT_DOP7.md).

Шаг 1б `c_posle` (после `hvost`, до `predel_nochi`): у длинного отрезка позиции, открытого в прошлые дни и закрытого по причине `vremya`
в утренние часы (исполнение до 12:00) дня выхода, решение о выходе — на закрытии первого бара бумаги этого дня с началом ≥ `s`,
у которого close > open, но не позже бара перед баром с началом `do` (по часам: исполнение на открытии бара `do`). Исполнение — по
открытию следующего бара. Решение на баре t знает только open и close баров ≤ t. Код причины: найден растущий бар — `rost`,
выход по сроку `do` — прежняя `vremya`.
"""
from __future__ import annotations

import numpy as np

VREMYA, ROST = 1, 9  # индексы c_ispolnenie.PRICHINY_VSE
POLDEN = 720  # выход по ядру в 12:00 и позже (не утренний) не трогается


def _otrezki(poz):
    nz = poz != 0.0
    pred = np.concatenate([[False], nz[:-1]])
    sled = np.concatenate([nz[1:], [False]])
    return np.flatnonzero(nz & ~pred), np.flatnonzero(nz & ~sled)


def _reshenie(mn, o, c, a, b, s, do):
    """Бар решения дня [a, b] и причина (ROST | VREMYA); None — у дня нет бара раньше `do`."""
    pozdno = np.flatnonzero(mn[a:b + 1] >= do)
    posl = (a + pozdno[0] - 1) if len(pozdno) else b  # последний бар с началом < do
    if posl < a:
        return None
    for i in range(a, posl + 1):
        if mn[i] >= s and c[i] > o[i]:
            return i, ROST
    return posl, VREMYA


def primenit(b, poz, kod, vr):
    """`b` — бары бумаги (`vremya`, `den`, `open`, `close`), `poz`, `kod` — позиции и коды причин на барах решения,
    `vr` — {"s": "ЧЧ:ММ", "do": "ЧЧ:ММ"} → (новая poz, новый kod)."""
    s_mn, do_mn = (int(vr[k][:2]) * 60 + int(vr[k][3:]) for k in ("s", "do"))
    vremya = b["vremya"]
    mn = (vremya.dt.hour * 60 + vremya.dt.minute).to_numpy()
    den = b["den"].to_numpy()
    o, c = b["open"].to_numpy(np.float64), b["close"].to_numpy(np.float64)
    n, nov, kod_n = len(poz), poz.copy(), kod.copy()
    for s, e in zip(*_otrezki(poz)):
        if poz[s] <= 0.0 or e + 1 >= n or kod[e] != VREMYA or den[e + 1] == den[s] or mn[e + 1] >= POLDEN:
            continue
        a = int(np.searchsorted(den, den[e + 1], "left"))
        b_ = int(np.searchsorted(den, den[e + 1], "right")) - 1
        res = _reshenie(mn, o, c, a, b_, s_mn, do_mn)
        if res is None:
            continue
        lb, prichina = res
        if lb >= e + 1:
            nov[e + 1:lb + 1] = np.where(nov[e + 1:lb + 1] != 0.0, nov[e + 1:lb + 1], poz[s])
        elif lb < e:
            nov[lb + 1:e + 1] = 0.0
        kod_n[e] = 0
        kod_n[lb] = prichina
    return nov, kod_n


if __name__ == "__main__":
    import pandas as pd
    t = pd.to_datetime(["2021-03-01 18:30", "2021-03-02 10:00", "2021-03-02 10:10", "2021-03-02 10:20", "2021-03-02 10:30"])
    bb = pd.DataFrame({"vremya": t, "den": t.normalize(), "open": [1, 1, 1, 1, 1.0], "close": [1, 0.9, 1.1, 1, 1.0]})
    p0 = np.array([1.0, 1.0, 1.0, 1.0, 0.0])
    k0 = np.array([0, 0, 0, VREMYA, 0], np.int8)
    p1, k1 = primenit(bb, p0, k0, {"s": "10:00", "do": "10:30"})
    assert list(p1) == [1.0, 1.0, 1.0, 0.0, 0.0] and k1[2] == ROST and k1[3] == 0, (p1, k1)
    print("c_vyhod_rost: самопроверка пройдена")
