"""K49: общее для тестов `test_kontr_pr_k49_*` — синтетика `ves.po_sile`, `razryv_otkr.uderzhanie_dnej`, `razryv_otkr.vtoroj_den` (10-минутные бары руками, помощники K28, K47, K48). Сети и настоящих данных нет.

Короткая история — `K.ISTORIYA` (дни 0…5, C(D−1) = 101), D = 6, окно 5: разрыв вниз до `VNIZ` = 101·exp(−0,05), цель U = O + 0,5·(101 − O) = `U_DL`; вверх — `VVERH`, `U_KR`.
Длинная история `HIST20` (24 дня, закрытия 100 / 101 попеременно, C(D−1) = 101), D = 24, окно 20: σ20 — выборочное (ddof = 1) отклонение последних 20 доходностей, посчитанное циклом; `otkr(s, storona)` — открытие дня D с |z| = s.
Дни — списки 12 баров (o, h, l, c); индекс первого бара дня k в ряду — 12·k. `pl(c, b3=(…))` — плоский день c с заменой отдельных баров.
"""
import math

import numpy as np

import kontr_pr_k28 as K
import kontr_pr_k48 as T48
from moex_volatility.kontr.pravila import razryv_otkr, vnutridnevnye as vn

G = 0.05
VVERH, VNIZ = 101.0 * math.exp(G), 101.0 * math.exp(-G)
U_DL, U_KR = VNIZ + 0.5 * (101.0 - VNIZ), VVERH + 0.5 * (101.0 - VVERH)
HIST20 = tuple(100.0 if i % 2 == 0 else 101.0 for i in range(24))
_R = [math.log(HIST20[i] / HIST20[i - 1]) for i in range(4, 24)]
_M = sum(_R) / 20
SIGMA20 = (sum((x - _M) ** 2 for x in _R) / 19) ** 0.5


def otkr(s, storona=-1):
    """Открытие дня D = 24 истории `HIST20` с |z| = s (storona = −1 — вниз, длинная; +1 — вверх, короткая)."""
    return 101.0 * math.exp(storona * s * SIGMA20)


def blok(**kw):
    """Блок `razryv_otkr` S1: z, окно 5, порог 1,5, цель 0,5, `maks_signalov` 5; kw — замены полей."""
    return {**K.ro("z", 5, 1.5, 0.5), "maks_signalov": 5, **kw}


def pravila(sid="S1", pr_kw=None, var_kw=None, s1=None, **kw):
    """Набор правил S1 / S2 варианта; kw — поля блока `razryv_otkr` (обе стратегии; S2 — `polosa_doh`, порог 1,0 если не задан), s1 — замены только у S1 (`sila`), pr_kw — поля набора правил (`ves`),
    var_kw — поля карточки."""
    b1 = {**blok(**kw), **(s1 or {})}
    b2 = {**blok(**kw), "sila": "polosa_doh", **({} if "porog" in kw else {"porog": 1.0})}
    return getattr(K.variant_(*(K.pravila_d("razryv_otkr", b, "obe", **(pr_kw or {})) for b in (b1, b2)), **(var_kw or {})), sid)


def pl(c, **bary):
    """Плоский день c (12 баров); bary — {'b3': (o, h, l, c)} — замены баров по номеру."""
    b = {int(k[1:]): v for k, v in bary.items()}
    return [b.get(i, (c, c, c, c)) for i in range(12)]


def dni(*posle, o=VNIZ, kratko=False):
    """Короткая история + день D (плоский, открытие и закрытие o) + дни posle."""
    return T48.dni_zakr(K.ISTORIYA, T48.den(o)) + list(posle)


def dni20(s, storona=-1, *posle):
    """Длинная история `HIST20` + день D (плоский, |z| = s) + дни posle."""
    o = otkr(s, storona)
    return [K.pl(c) for c in HIST20] + [T48.den(o)] + list(posle)


def ist(dd, sob=None, datas=None):
    """Источник одной бумаги AFLT; datas — даты дней (по умолчанию рабочие дни); sob — выплаты."""
    import kontr_pr_k47 as T7
    return T7.ist_datami(dd, datas, sob) if (datas is not None or sob is not None) else K.istochnik(dd)


def sd(ist_, p, e=0, modul=razryv_otkr, vn_mod=None, div=False):
    """Сделки `modul.sdelki` по AFLT: [(бар входа, цена входа, бар выхода, цена выхода, сторона[, размер])]; `maks_signalov` — настоящим `chislo_signalov`."""
    vh = ist_.ryad("10m", "osnovnaya", "AFLT", div, "osnovnaya")
    chislo = razryv_otkr.chislo_signalov(ist_, p, div, "osnovnaya", None) if p.razryv_otkr.maks_signalov is not None else None
    dop = (np.ones(vh.n, dtype=bool),) * 2 if vn_mod is None else vn_mod.dopusk(ist_, vh, "AFLT", p, div, "osnovnaya")
    return modul.sdelki(vh, vn.Dni(vh), dop, p, e, 0, None, chislo)
