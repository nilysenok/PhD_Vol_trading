"""K29: общее для тестов `test_kontr_pr_k29_*` — синтетический мир (3 бумаги, 10-минутные бары, из них 1h/4h/1d), карточки членов разных ТФ / `den` / блоков,
карточки сборок, чтение таблиц, независимая сумма рядов. Сети и настоящих данных нет.

Мир: 160 рабочих дней с 04.03.2019, бары 06:50–23:40 (основная сессия 09:50–19:00); выплаты — 2 руб. раз в 20 дней (цена ≈ 100–116), поэтому определение
с дивидендами и без дают разные числа. Члены: `d1` (1d, `den` = osnovnaya), `d2` (1d, `den` = fajl, `vhod.okno` другое), `w1` (1w), `r1` (10m, блок `razryv_otkr`, обе стороны).
"""
import json
from dataclasses import replace

import numpy as np
import pandas as pd

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import krug, pokazateli_schet as ps

BUM3 = ("AFLT", "SBER", "LKOH")
PER = ps.Period(pd.Timestamp("2019-03-04"), pd.Timestamp("2019-12-31"), None, 0, pd.Timestamp("2019-03-04"), pd.Timestamp("2019-12-31"))
ES = (0, 1)
_MIR = {}


def mir(bumagi=BUM3):
    """(tfd, ind, b10) — один раз на процесс для набора бумаг."""
    if bumagi not in _MIR:
        b10 = S.bary_10m(160, 3, start="2019-03-04", bumagi=bumagi)
        _MIR[bumagi] = (S.vse_tf(b10), S.indeks_iz_10m(b10), b10)
    return _MIR[bumagi]


def vyplaty(n=160, shag=20, summa=2.0, bumagi=BUM3):
    d = pd.bdate_range("2019-03-04", periods=n)
    return {t: [(np.datetime64(d[i], "D"), summa) for i in range(30, n, shag)] for t in bumagi}


def ist_mira(b10=None, bumagi=BUM3):
    """Источник мира; b10 — подменные 10-минутные бары (для проб честности), по ним же пересчитываются 1h/4h/1d. bumagi = 17 бумаг — для кругов (`krug` считает 17)."""
    tfd, ind, b = mir(bumagi)
    if b10 is not None:
        tfd = S.vse_tf(b10)
    return krug.istochnik(lambda tf: tfd[tf], lambda tf: ind[tf], sobytiya_tablica=vyplaty(bumagi=bumagi))


def _s(tf, okno, porog, den_vyhod=None, **kw):
    return {"tf_signala": tf, "tf_vhoda": "1d", "vhod": {"okno": okno, "porog": porog}, "napravleniya": "dlinnye",
            "vyhod": den_vyhod or {"srednyaya": {"tip": "z", "z": 0.4}, "max_bar": 5}, **kw}


def _r(sila, okno=5, porog=1.0):
    return {"tf_signala": "10m", "tf_vhoda": "10m", "napravleniya": "obe", "vyhod": {"srednyaya": {"tip": "net"}},
            "razryv_otkr": {"sila": sila, "okno": okno, "porog": porog, "cel": 0.5, "vyhod_vremya": None}}


def karta(imya, vid=None, dividendy=False):
    """Словарь карточки члена: d1, d2, w1, r1."""
    vid = vid or imya
    if imya == "d1":
        d = {"S1": _s("1d", 10, 1.0), "S2": _s("1d", 10, 1.0, napravleniya="obe"), "den": "osnovnaya"}
    elif imya == "d2":
        d = {"S1": _s("1d", 7, 0.8, napravleniya="obe"), "S2": _s("1d", 12, 1.2), "den": "fajl"}
    elif imya == "w1":
        d = {"S1": _s("1w", 4, 0.5), "S2": _s("1w", 5, 0.7), "den": "osnovnaya"}
    else:
        d = {"S1": _r("z"), "S2": _r("polosa"), "den": "osnovnaya"}
    return {"id": vid, **d, "dividendy": dividendy}


def chlen(variant, strategiya="S1", ves=1.0):
    return {"variant": variant, "strategiya": strategiya, "ves": ves}


def sborka(vid, s1, s2=None):
    """Словарь карточки сборки: s1, s2 — списки членов (`chlen`); s2 по умолчанию — те же варианты, стратегии S2, те же веса."""
    s2 = s2 if s2 is not None else [chlen(c["variant"], "S2", c["ves"]) for c in s1]
    return {"id": vid, "sborka": {"S1": s1, "S2": s2}}


def napisat(katalog, *karty):
    """Карточки (словари) в каталог `<id>.json`; возвращает каталог."""
    katalog.mkdir(parents=True, exist_ok=True)
    for k in karty:
        (katalog / f"{k['id']}.json").write_text(json.dumps(k, ensure_ascii=False, indent=1), encoding="utf-8")
    return katalog


def schitat(ist, v, dividendy=False, es=ES, bumagi=BUM3, per=PER):
    """{e: Rezultat} на периоде мира, шкала календарная."""
    return ps.schitat_variant(ist, replace(v, dividendy=dividendy), per, S.stavka_const, es=es, bumagi=bumagi, shkala="kalendarnaya")


def ryad_net(rs, t):
    """(дни, net) сборки или варианта по бумаге t."""
    r = rs.ryady[t]
    return r["dni"], r["net"]
