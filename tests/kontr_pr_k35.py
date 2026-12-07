"""K35: общее для тестов `test_kontr_pr_k35_*` — синтетика блоков `impuls`, `lozhnyj_proboj` с известным ответом (одна бумага AFLT, 10-минутные бары руками) и поля `dop.obem_z`.
Сети и настоящих данных нет. Основа — помощник K28 (`kontr_pr_k28`): дни по 12 баров, бар i начинается в 09:50 + 10·i минут (10:10 — бар 2, 10:50 — бар 6, 11:20 — бар 9, 11:40 — бар 11).
"""
import numpy as np

import kontr_pr_k28 as K

COMM = K.COMM
pl, baru, dnevnoj, mut, istochnik, pravila_d, nj, ro, df_iz, indeks_df = K.pl, K.baru, K.dnevnoj, K.mut, K.istochnik, K.pravila_d, K.nj, K.ro, K.df_iz, K.indeks_df
NB = 12


def ip_(sila="z", vremya="10:50", okno=5, porog=2.0, cel=None, vyhod_vremya=None):
    return {"sila": sila, "vremya": vremya, "okno": okno, "porog": porog, "cel": cel, "vyhod_vremya": vyhod_vremya}


def lp_(uroven="ekstremum", okno=1, porog=None, do_vremeni="16:50", cel=None, vyhod_vremya=None):
    return {"uroven": uroven, "okno": okno, "porog": porog, "do_vremeni": do_vremeni, "cel": cel, "vyhod_vremya": vyhod_vremya}


def pravila(imya, blok, sid="S1", **kw):
    """Набор правил `sid` с блоком `blok`; второй набор — допустимый блок по умолчанию (у S1 `sila`/`uroven` другие, чем у S2)."""
    if imya == "impuls":
        drugoj = ip_("polosa" if sid == "S1" else "z")
    else:
        drugoj = lp_("polosa", 5, 1.0) if sid == "S1" else lp_()
    a, b = K.pravila_d(imya, blok, **kw), K.pravila_d(imya, drugoj, **kw)
    v = K.variant_(a, b) if sid == "S1" else K.variant_(b, a)
    return getattr(v, sid)


def sdelki(dni, imya, blok, modul, sid="S1", e=0, **kw):
    """(источник, результат `baru`, массив сделок AFLT исполнения e: строки [бар входа, сторона, gross, комиссия])."""
    ist = istochnik(dni)
    x = baru(ist, pravila(imya, blok, sid, **kw), modul)
    return ist, x, x[3][e]["AFLT"][0]


def den_i(o, p, hvost=(), b=6, n=NB, hi=None, lo=None):
    """День `impuls`: бары 0…b−1 плоские по o; бар b — открытие o, закрытие p; дальше `hvost` [(o, h, l, c)], недостающие до n баров — плоские по последнему закрытию (n ≤ b — день короче)."""
    bars = [(o, o, o, o)] * b + [(o, max(o, p) if hi is None else hi, min(o, p) if lo is None else lo, p)]
    bars += list(hvost)
    while len(bars) < n:
        bars.append((bars[-1][3],) * 3 + (bars[-1][3],))
    return bars[:n]


ISTORIYA_I = [den_i(100.0, c) for c in (101.0, 99.0, 101.0, 99.0, 101.0)]      # импульсы ln 1,01; ln 0,99; …; окно 5 дней: M ≈ 0,0033, S ≈ 0,0109
HVOST_DOLG = [(95.2, 97.6, 94.8, 95.5), (95.5, 97.0, 95.0, 96.0), (96.0, 98.0, 95.8, 97.0), (97.0, 97.2, 96.5, 96.8), (96.8, 97.0, 96.2, 96.6)]
HVOST_KOR = [(105.8, 106.0, 102.8, 105.0), (105.0, 105.5, 104.5, 105.0), (105.0, 105.2, 102.0, 102.5), (102.5, 103.0, 102.2, 102.4), (102.4, 102.6, 101.8, 102.0)]


def impuls_dni(d6):
    return ISTORIYA_I + [d6, pl(100.0)]


def sd(x, ddof=1):
    m = sum(x) / len(x)
    return (sum((a - m) ** 2 for a in x) / (len(x) - ddof)) ** 0.5


def ekstr_den(d):
    """День прошлого с крайностями low 98 / high 102 (плоский 100 + один бар)."""
    return pl(100.0, 3) + [(100.0, 102.0, 98.0, 100.0)] + pl(100.0, 8)


def lozh_dni(d6, okno=1):
    """Дни `lozhnyj_proboj` (D = день 5, база 60 баров): ekstremum — день 4 с low 98 / high 102 (Lн = 98, Lв = 102); polosa (okno = 5) — закрытия дней 0…4: 100, 102, 98, 102, 98 (M = 100, S = 2)."""
    if okno == 5:
        return [pl(c) for c in (100.0, 102.0, 98.0, 102.0, 98.0)] + [d6, pl(100.0)]
    return [pl(100.0)] * 4 + [ekstr_den(None), d6, pl(100.0)]


def lozh_den(bary, n=NB):
    """День D: бары 0… заданы руками, до n — плоские по последнему закрытию."""
    bars = list(bary)
    while len(bars) < n:
        bars.append((bars[-1][3],) * 4)
    return bars


DLONG = lozh_den([(100.0, 100.0, 100.0, 100.0), (100.0, 100.0, 96.5, 97.0), (97.0, 98.8, 96.0, 98.5), (98.6, 100.2, 98.2, 98.8), (98.8, 99.2, 98.5, 99.0),
                  (99.0, 100.1, 98.9, 99.3)] + [(99.3,) * 4] * 5 + [(99.3, 99.6, 99.2, 99.5)])
DSHORT = lozh_den([(100.0, 100.0, 100.0, 100.0), (100.0, 103.5, 100.0, 103.0), (103.0, 104.0, 101.2, 101.5), (101.4, 101.6, 99.9, 101.0), (101.0, 101.0, 100.2, 100.4),
                   (100.4, 100.4, 99.8, 100.0)] + [(100.0,) * 4] * 5 + [(100.0, 100.0, 98.8, 99.0)])


def df_dnevnoj(close, vol):
    """Дневные бары для `dop.obem_z` (как `kadry_1d` старых тестов): open = предыдущее закрытие, объём — `vol`."""
    import pandas as pd
    c = np.asarray(close, float)
    d = pd.bdate_range("2020-01-01", periods=len(c))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"datetime": d, "open": o, "high": np.maximum(o, c) + 0.01, "low": np.minimum(o, c) - 0.01, "close": c, "volume": np.asarray(vol, float), "sessiya": "den"})
