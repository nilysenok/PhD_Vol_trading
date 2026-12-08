"""Ц2а: события входа S5 и S6 и фильтры (контракт C_KONTRAKT.md, раздел 3, п. 5; стык 18).

sobytiya(bary, op) -> dict массивов длины bary (одна бумага; столбцы — раздел 2.1 контракта):
  napr (int8: -1, 0, +1; фильтры входа и okno_vhoda применены), sila (float64 >= 0), i_urovnya (int8),
  napr_syroj (int8; сторона события после `storony`, до okno_vhoda и фильтров: по нему работает выход
  «protiv» — фильтры действуют только на вход; добавлено к стыку 18, лишний ключ стык не ломает).
Векторно, без состояния: значение на баре t зависит только от строк <= t. NaN в нужном столбце — события нет.
primenit_shirinu(rynok, sob, porog) — `filtr_shirina` (раздел 8 контракта): счёт по сетке времени между бумагами; зовёт c_dvizhok.
"""
from __future__ import annotations

import importlib

import numpy as np

from c_propuski import maska_indeksa
from c_urovni_dop import NAZVANIYA, maska_obema_vremya, matrica_urovnej, sila_obem
from c_variant import minuty, normalizovat

IUR = {"S2": 0, "S1": 1, "P": 2, "R1": 3, "R2": 4, "S3": 5, "R3": 6}  # i_urovnya (стык 18, DOP3 раздел 3)


def _urovni_s5(bary, op):
    """[(i_urovnya, X)] выбранных уровней по порядку i_urovnya. Прежние варианты — столбцы rynok как были; иные — c_urovni_dop."""
    nazv = sorted(op["urovni"], key=IUR.__getitem__)
    staroe = op.get("urovni_vid", "klass") == "klass" and op.get("urovni_period", "den") == "den" and not {"S3", "R3"} & set(nazv)
    if staroe:
        return [(IUR[u], _massiv(bary, u)) for u in nazv]
    m = matrica_urovnej(bary, op)
    return [(IUR[u], m[:, NAZVANIYA.index(u)]) for u in nazv]


def _massiv(bary, imya):
    return bary[imya].to_numpy(dtype=np.float64)


def _predydushchee(x):
    """close предыдущего бара этой бумаги; у первого бара — NaN."""
    return np.concatenate([[np.nan], x[:-1]])


def _usloviya_s5(op, pc, X, lo, hi, c):
    """Длинное и короткое условие одного уровня X (раздел 3, п. 5, четыре строки таблицы S5)."""
    if op["rezhim"] == "otskok":
        dl, ko = (pc > X) & (lo <= X), (pc < X) & (hi >= X)
        if op["podtverzhdenie"]:
            dl, ko = dl & (c > X), ko & (c < X)
    elif op["podtverzhdenie"]:
        dl, ko = (pc <= X) & (c > X), (pc >= X) & (c < X)
    else:
        dl, ko = (pc <= X) & (hi > X), (pc >= X) & (lo < X)
    return dl, ko


def _luchshij_po_storone(luchshaya, nomer, usl, sila, j):
    """Обновить лучшую силу стороны уровнем j (при равенстве — первый уровень по порядку S2…R2)."""
    s = np.where(usl & np.isfinite(sila), sila, -1.0)
    luchshe = s > luchshaya
    return np.where(luchshe, s, luchshaya), np.where(luchshe, j, nomer)


def _sobytiya_s5(bary, op):
    c, lo, hi = _massiv(bary, "close"), _massiv(bary, "low"), _massiv(bary, "high")
    a = _massiv(bary, "atr")
    a = np.where(a > 0, a, np.nan)
    pc = _predydushchee(c)
    n = len(c)
    sl, nl = np.full(n, -1.0), np.full(n, -1, dtype=np.int64)
    ss, ns = np.full(n, -1.0), np.full(n, -1, dtype=np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        for j, X in _urovni_s5(bary, op):
            dl, ko = _usloviya_s5(op, pc, X, lo, hi, c)
            sila = np.abs(c - X) / a
            sl, nl = _luchshij_po_storone(sl, nl, dl, sila, j)
            ss, ns = _luchshij_po_storone(ss, ns, ko, sila, j)
    dlinnoe, korotkoe = sl >= 0, ss >= 0
    odna = dlinnoe != korotkoe  # обе стороны на одном баре — события нет
    napr = np.where(odna & dlinnoe, 1, np.where(odna & korotkoe, -1, 0))
    sila = np.where(napr == 1, sl, np.where(napr == -1, ss, 0.0))
    iur = np.where(napr == 1, nl, np.where(napr == -1, ns, -1))
    return napr, sila, iur


def _sobytiya_s6(bary, op):
    c = _massiv(bary, "close")
    W = _massiv(bary, "vwap_" + op["vwap"])
    a = _massiv(bary, "atr")
    a = np.where(a > 0, a, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        niz = c <= W - op["otkl_atr"] * a  # NaN -> False
        verh = c >= W + op["otkl_atr"] * a
        sila = np.abs(c - W) / a
    vhod_niz = niz & ~np.concatenate([[True], niz[:-1]])  # вход в зону, не состояние; у первого бара нет «до»
    vhod_verh = verh & ~np.concatenate([[True], verh[:-1]])
    dlinnoe, korotkoe = (vhod_niz, vhod_verh) if op["rezhim"] == "otskok" else (vhod_verh, vhod_niz)
    napr = np.where(dlinnoe, 1, np.where(korotkoe, -1, 0))
    sila = np.where(napr != 0, np.nan_to_num(sila, nan=0.0), 0.0)
    return napr, sila, np.full(len(c), -1)


def _razreshen_vhod(bary, op, napr):
    """Маска баров, на которых вход допустим: okno_vhoda и фильтры (раздел 2.2); только на вход."""
    vr = bary["vremya"]
    minuta = (vr.dt.hour * 60 + vr.dt.minute).to_numpy()
    a, b = (minuty(t) for t in op["okno_vhoda"])
    ok = (minuta >= a) & (minuta < b)
    if op["filtr_obem"] is not None and op.get("tf_sobytij") == "M30":  # Ц17е, ДОП5 раздел 4: объём блока из трёх баров
        ok &= importlib.import_module("c_blok").maska_obema_bloka(bary, op["filtr_obem"])
    elif op["filtr_obem"] is not None:
        with np.errstate(invalid="ignore"):
            ok &= _massiv(bary, "volume") >= op["filtr_obem"] * _massiv(bary, "obem_sr")
    if op.get("filtr_obem_vremya") is not None:  # объём того же времени дня (DOP3 раздел 3); сочетается с filtr_obem
        ok &= maska_obema_vremya(bary, op["filtr_obem_vremya"])
    if op.get("propusk_indeks") is not None:  # Ц13в, ДОП4 раздел 12: внутридневное изменение IMOEX на баре сигнала; сочетается с filtr_rynok
        ok &= maska_indeksa(bary, **op["propusk_indeks"])
    for pole, flag_imya, nomer in (("filtr_rynok", "tr_rynok_", "rynok_sma"), ("filtr_trend", "tr_bum_", "trend_sma")):
        if op[pole] is None:
            continue
        flag = bary[flag_imya + str(op[nomer])].to_numpy()
        if op[pole] == "vyshe":
            ok &= flag == 1
        elif op[pole] in ("po_storone", "po_trendu"):
            ok &= ((napr == 1) & (flag == 1)) | ((napr == -1) & (flag == -1))
        else:  # protiv
            ok &= ((napr == 1) & (flag == -1)) | ((napr == -1) & (flag == 1))
    return ok


def sobytiya(bary, op):
    """События одной бумаги по описанию варианта op (раздел 3, п. 5; стык 18).
    `sila_po` ("otkl" | "obem") читается из op (умолчание "otkl"; сигнатура стыка 18 не меняется). Поле верхнего уровня: op второго
    правила `vtoroe` должен получить его от вызывающего (c_dvizhok / c_posle, лист Ц11в), в `vtoroe.opisanie` его нет.
    При заданном `ryad_signala` (ДОП8) индекс считается по всем бумагам рынка — одной бумаге его не вычислить: `sobytiya_ryada`."""
    return _sobytiya(bary, normalizovat(op), None)


def sobytiya_ryada(bary, op, ryad):
    """Ц43а, ДОП8: события бумаги при заданном `ryad_signala`; `ryad` — её ряд x (`c_ryad_signala.ryady`, считает движок `c_dvizhok`)."""
    return _sobytiya(bary, normalizovat(op), ryad)


def _sobytiya(bary, op, ryad):
    if op.get("ryad_signala") is not None:  # уровни и пробой — по ряду «цена / индекс остальных»; фильтры и выходы — по цене
        if ryad is None:
            raise ValueError("ryad_signala: ряд бумаги не передан (его считает движок по всем бумагам рынка): sobytiya_ryada")
        napr, sila, iur = importlib.import_module("c_ryad_signala").sobytiya(bary, op, ryad, IUR)
    elif ryad is not None:
        raise ValueError("ryad передан, но ryad_signala в описании не задано")
    elif op.get("tf_sobytij") == "M30":  # Ц17е, ДОП5 раздел 4: событие базы — по закрытию 30-минутного блока (только S6, только база)
        napr, sila, iur = importlib.import_module("c_blok").sobytiya_m30(bary, op)
    else:
        napr, sila, iur = (_sobytiya_s5 if op["strategiya"] == "S5" else _sobytiya_s6)(bary, op)
    if op.get("sila_po", "otkl") == "obem":
        sila = sila_obem(bary, op)
    if op["storony"] == "long":
        napr = np.where(napr == 1, 1, 0)  # короткие события не существуют вовсе
    razresheno = _razreshen_vhod(bary, op, napr)
    itog = np.where(razresheno, napr, 0)
    return {
        "napr": itog.astype(np.int8),
        "sila": np.where(itog != 0, sila, 0.0).astype(np.float64),
        "i_urovnya": np.where(itog != 0, iur, -1).astype(np.int8),
        "napr_syroj": napr.astype(np.int8),
    }


def _pervye_dni(bary, sob, storona, M):
    """Ключи день·M + i_setki первого сырого события стороны у каждой бумаги в каждом её дне (по возрастанию в бумаге)."""
    chasti = []
    for tk, b in bary.items():
        syr = np.asarray(sob[tk].get("napr_syroj", sob[tk]["napr"])) == storona
        kl = b["i_dnya"].to_numpy(np.int64)[syr] * M + b["i_setki"].to_numpy(np.int64)[syr]
        den = kl // M
        chasti.append(kl[np.concatenate([[True], den[1:] != den[:-1]])] if len(kl) else kl)
    return np.sort(np.concatenate(chasti))


def primenit_shirinu(rynok, sob, porog):
    """`filtr_shirina` (раздел 8 контракта): вход на баре t остаётся, только если число бумаг (включая эту), у которых в этот день
    на барах с началом ≤ началу t было сырое событие той же стороны, ≥ `porog`. `sob` — dict бумага -> результат `sobytiya`;
    возвращается новый dict (вход не меняется). Счёт по сетке времени `i_setki`: бары позже t не участвуют."""
    M = len(rynok["setka"]) + 1
    novye = {tk: {k: np.array(v, copy=True) for k, v in s.items()} for tk, s in sob.items()}
    for storona in (1, -1):
        pervye = _pervye_dni(rynok["bary"], sob, storona, M)
        for tk, b in rynok["bary"].items():
            n = novye[tk]
            idx = np.flatnonzero(n["napr"] == storona)
            den = b["i_dnya"].to_numpy(np.int64)[idx]
            kl = den * M + b["i_setki"].to_numpy(np.int64)[idx]
            chislo = np.searchsorted(pervye, kl, side="right") - np.searchsorted(pervye, den * M, side="left")
            slabye = idx[chislo < porog]
            n["napr"][slabye], n["sila"][slabye], n["i_urovnya"][slabye] = 0, 0.0, -1
    return novye


if __name__ == "__main__":
    import pandas as pd
    t = pd.date_range("2021-03-01 10:00", periods=4, freq="h")
    b = pd.DataFrame({"vremya": t, "open": 100.0, "high": 101.0, "low": 99.0, "close": [100.0, 98.0, 98.0, 100.0],
                      "volume": 1.0, "atr": 2.0, "vwap_den": 100.0})
    r = sobytiya(b, {"strategiya": "S6"})
    assert list(r["napr"]) == [0, 1, 0, 0], r["napr"]
    print("c_signaly: самопроверка пройдена")
