"""K39: общее для тестов `test_kontr_pr_k39_*` — синтетика полей `ves.mnozhitel` (сценарий разрыва K37: 17 рядов, день D = 6) и `impuls.maks_signalov` (сценарий импульса K35: 17 рядов,
день D = 5, бар B = 6 — 10:50, «закрытие t» — вход на баре 66). Сети и настоящих данных нет."""
import numpy as np
import pandas as pd

import kontr_pr_k28 as K
import kontr_pr_k35 as I
import kontr_pr_k37 as H
from moex_volatility.kontr.pravila import impuls, pokazateli, pokazateli_schet as ps, shirota, signaly, variant

BUMAGI = shirota.BUMAGI
COMM = K.COMM
PER = ps.Period(pd.Timestamp("2015-01-01"), pd.Timestamp("2016-12-31"))
LONG = I.den_i(100.0, 95.0, I.HVOST_DOLG)          # импульс ln 0,95 — длинная
SHORT = I.den_i(100.0, 106.0, I.HVOST_KOR)         # импульс ln 1,06 — короткая
PLOSKIJ = I.den_i(100.0, 100.0)                    # импульс 0 — сигнала нет
RF = 0.001                                       # ставка в день в примере про Шарп


def stavka(rf=RF):
    """Ставка в день: rf = 0 — нулевая; иначе растёт по датам от 0,5·rf до 1,5·rf (переменная — как настоящий ряд)."""
    return lambda d: (np.linspace(0.5 * rf, 1.5 * rf, len(d)), np.full(len(d), 0.1))


# ---- ves (разрыв на открытии) ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def variant_ves(m=None, ms=5):
    """Набор правил S1 с `razryv_otkr` (`maks_signalov` = ms) и `ves.mnozhitel` = m (None — поля нет)."""
    return H.variant37({"maks_signalov": ms}, **({"ves": {"mnozhitel": m}} if m is not None else {})).S1


def ryady(ist, p, es=(0, 1)):
    """(pos, gro, kom, sdel) набора правил p по барам — через общий вход движка (`pokazateli_schet.barnye_ryady`: умножение `ves` — там)."""
    return ps.barnye_ryady(ist, "S1", p, es, PER, BUMAGI, COMM, False, 0, PER.nachalo)


def portfel(ist, p, e=0, rf=RF):
    """Дневной портфель 1/17 набора правил p (общие `pokazateli.dnevnoj`, `portfel_ryadov`): DataFrame, ряды по бумагам."""
    pos, gro, kom, _ = ryady(ist, p, (e,))
    vh = {t: ist.ryad("10m", "osnovnaya", t, False, "osnovnaya") for t in BUMAGI}
    ry = {t: pokazateli.dnevnoj(vh[t].t, pos[e][t], gro[e][t], kom[e][t], 0, vh[t].n) for t in BUMAGI}
    return pokazateli.portfel_ryadov(ry, BUMAGI, stavka(rf))[0], ry


# ---- impuls.maks_signalov ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def istochnik_i(sig, tikery=BUMAGI, porcha=None):
    """Источник 17 бумаг (`tikery` — порядок): sig {тикер: день D (бары)}, остальные — плоский день D; porcha(тикер, дни) → дни. Возвращает (источник, число баров)."""
    dfs = {}
    for t in tikery:
        dni = I.impuls_dni(sig.get(t, PLOSKIJ))
        dfs[t] = K.df_iz(porcha(t, dni) if porcha else dni)
    n = len(next(iter(dfs.values())))
    idf = K.indeks_df(7)
    return signaly.Istochnik(lambda tf: dfs, lambda tf: idf, None), n


def variant_i(m=None, **kw):
    """Набор правил S1 (`z`) с блоком `impuls` и `maks_signalov` = m (None — поля нет); kw — поля набора правил (`napravleniya`, `ves`)."""
    b = {} if m is None else {"maks_signalov": m}
    s1 = K.pravila_d("impuls", {**I.ip_("z"), **b}, **kw)
    s2 = K.pravila_d("impuls", {**I.ip_("polosa"), **b}, **kw)
    return K.variant_(s1, s2).S1


def sdelki_i(ist, p, n, bumagi=BUMAGI, es=(0, 1), modul=impuls):
    """{e: {тикер: массив сделок (k, 4)}} блока `impuls` набора правил p (модуль можно подменить мутантом)."""
    x = modul.baru(ist, "S1", p, es, tuple(bumagi), COMM, 0, False, "osnovnaya", {t: (0, n) for t in bumagi})
    return {e: {t: x[3][e][t][0] for t in bumagi} for e in es}


def torgovali(sd, e=0):
    return sorted(t for t, a in sd[e].items() if len(a))
