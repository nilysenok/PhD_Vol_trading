"""K38: общее для тестов `test_kontr_pr_k38_*` — синтетика полей `razryv_otkr.otn_10` (10-минутные бары руками, помощник K28/K37) и `otbor.oborot` (17 бумаг с заданными объёмами). Сети и данных нет.

`otn_10`: история — шесть плоских дней (закрытия 100, 101, 100, 101, 100, 101), день D = 6 (бары 72…83): бар 0 (09:50) плоский на C0 = 101, бары 1…11 (10:00 и далее) на уровне P = C0·e^g;
индекс — шесть плоских дней по 1000, в день D бар 0 на 1000, бары 1…11 на I = 1000·e^{g^инд}. Бар 10:00 — индекс бара 1 в дне (бар 73), следующий за ним — 74. Окно 5, порог 1,5, σ — `kontr_pr_k37.SIGMA`.
`oborot`: история 66 дней (чередование 100 / 101, последнее закрытие 101 = C0), день D = 66 с разрывом на открытии z = −3 у всех бумаг (бары дня D плоские на C0·e^{−3σ}); объём бара у бумаги i в день — V_i.
"""
import math

import numpy as np
import pandas as pd

import kontr_pr_k28 as K
import kontr_pr_k37 as H
from moex_volatility.kontr.pravila import shirota, signaly

BUMAGI, NB, COMM, SIGMA, C0 = shirota.BUMAGI, K.NB, K.COMM, H.SIGMA, H.C0
BAR_D, B10 = H.BAR_D, 1
OTN = {"otn_10": True}
HIST_O = 66                                                   # дней истории у `oborot`
BAR_DO = HIST_O * NB                                          # первый бар дня D у `oborot`


def den_d(p, bary=None):
    """День D бумаги: бар 0 плоский на C0, бары 1…11 плоские на p (либо готовые 12 баров `bary`)."""
    return bary or [(C0,) * 4] + [(p,) * 4] * (NB - 1)


def dni_otn(g, bary=None, hvost=1):
    """Дни бумаги: история, день D (разрыв g на баре 10:00), `hvost` дней дальше на уровне P."""
    p = C0 * math.exp(g)
    return [K.pl(c) for c in K.ISTORIYA] + [den_d(p, bary)] + [K.pl(p)] * hvost


def ind_otn(gi, bary=None, hvost=1):
    """Индекс: история 1000, день D (бар 0 на 1000, бары 1…11 на I = 1000·e^{gi}) либо готовые 12 баров `bary`, `hvost` дней на уровне I."""
    i = 1000.0 * math.exp(gi)
    return [K.pl(1000.0)] * 6 + [bary or [(1000.0,) * 4] + [(i,) * 4] * (NB - 1)] + [K.pl(i)] * hvost


def df_bez_bara(df, nomer_dnya, minuty):
    """DataFrame без бара дня `nomer_dnya` (рабочие дни с 05.01.2015) с началом в `minuty` (минуты суток)."""
    t = df["datetime"]
    d = K.daty(nomer_dnya + 1)[nomer_dnya]
    return df[~((t.dt.normalize() == d) & (t.dt.hour * 60 + t.dt.minute == minuty))].reset_index(drop=True)


def ist_otn(g, gi, bary=None, ibary=None, hvost=1, df_b=None, df_i=None):
    """(источник, число баров бумаги AFLT): бумага и индекс по сценарию `otn_10`; df_b / df_i — готовые DataFrame (подмена после сборки: фильтр `lambda df: df`)."""
    db = K.df_iz(dni_otn(g, bary, hvost))
    di = K.df_iz(ind_otn(gi, ibary, hvost))
    db, di = (df_b(db) if df_b else db), (df_i(di) if df_i else di)
    return signaly.Istochnik(lambda tf: {"AFLT": db}, lambda tf: di, None), len(db)


def variant38(blok, **kw):
    """Вариант: S1 (`z`) и S2 (`polosa_razryva`) с блоком `razryv_otkr` (поля `blok` — в оба); kw — поля набора правил."""
    return H.variant37(blok, **kw)


def sd10(g, gi, e=0, blok=OTN, sid="S1", **kw):
    """Сделки AFLT (массив (k, 4)) блока `razryv_otkr` с `otn_10`; g, gi — ln-разрывы бумаги и индекса на баре 10:00."""
    ist, n = ist_otn(g, gi, **kw)
    return H.sdelki17(ist, getattr(variant38(blok), sid), ("AFLT",), n=n)[e]["AFLT"]


def signal10(ist, okno=5, porog=1.5, sila="z", modul=None):
    """(длинная, короткая) по дням ряда AFLT: `razryv_otkr.signal` с `otn_10` (modul — мутантная копия `razryv_otkr`)."""
    from moex_volatility.kontr.pravila import razryv_otkr, vnutridnevnye as vn
    razryv_otkr = modul or razryv_otkr
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    return razryv_otkr.signal(vh, vn.Dni(vh), razryv_otkr.RazryvOtkr(sila, okno, porog, otn_10=True), ist.indeks("10m", "osnovnaya", "osnovnaya"))


# ---- `otbor.oborot`: 17 бумаг ------------------------------------------------------------------------------------------------------------------------------

def istoriya_o():
    """66 дней: чередование 100 / 101, последнее закрытие 101 (C0); σ окна 5 равна SIGMA."""
    return [100.0 + (i % 2) for i in range(HIST_O)]


def df_bumagi(v, kf=1.0, z=-3.0, den_vol=None, vol_hist=None, bez_dnej=0):
    """DataFrame 10-минуток бумаги: история `istoriya_o`, день D с разрывом z·σ на открытии, цены × kf; объём бара v (дни истории — vol_hist(день) при заданном, день D — den_vol при заданном);
    bez_dnej — число первых дней истории, которых нет (бумага с короткой историей: у неё `bez_dnej` дней меньше)."""
    c = istoriya_o()
    dni = [K.pl(x * kf) for x in c] + [K.pl(C0 * math.exp(z * SIGMA) * kf)] * 2
    df = K.df_iz(dni[bez_dnej:], start=str(K.daty(bez_dnej + 1)[bez_dnej].date()))
    nomer = np.repeat(np.arange(bez_dnej, len(dni)), NB)
    df["volume"] = [(vol_hist(int(k)) if vol_hist and k < HIST_O else (den_vol if den_vol is not None and k == HIST_O else v)) for k in nomer]
    return df


def ist17(ob, kf=None, porcha=None, **kw):
    """(источник, число баров): 17 бумаг, объём бара бумаги t — ob[t] (оборот ∝ ob[t]); kf[t] — множитель цен (VTBR: 5000); porcha(тикер) → kw для `df_bumagi` (подмена)."""
    kf = kf or {}
    dfs = {t: df_bumagi(ob[t], kf.get(t, 1.0), **({**kw, **(porcha(t) if porcha else {})})) for t in BUMAGI}
    idf = K.indeks_df(HIST_O + 2)
    return signaly.Istochnik(lambda tf: dfs, lambda tf: idf, None), max(len(d) for d in dfs.values())


def torgovye(ist, n, ob, **kw):
    """Тикеры, по которым есть сделка S1 `razryv_otkr` (`z`, окно 5, порог 1,5) при `otbor.oborot` = ob (None — без отбора)."""
    p = H.variant37({}, **({"otbor": {"oborot": ob}} if ob else {}), **kw).S1
    sd = H.sdelki17(ist, p, BUMAGI, es=(0,), n=n)
    return sorted(t for t, a in sd[0].items() if len(a))


def ob_(okno=60, n=3, storona="verh"):
    return {"okno": okno, "n": n, "storona": storona}


def mut(modul, staroe, novoe):
    return K.mut(modul, staroe, novoe)
