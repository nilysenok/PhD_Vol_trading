"""K29, G3: члены с разными ТФ (1d, 1w, 10m), `den` (fajl / osnovnaya) и блоками (`razryv_otkr`) в одной сборке; оба определения дивидендов и оба исполнения;
у члена берётся определение и исполнение текущего расчёта, а не своё из JSON; мутанты «другое исполнение» и «другое определение»; честность: порча будущего
не меняет прошлых рядов сборки. Известный ответ — независимый pandas-расчёт (`test_kontr_pr_k29_summa._summa`)."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k29 as K
import kontr_pr_sint as S
from kontr_pr_k25 import mutirovat
from moex_volatility.kontr.pravila import pokazateli_schet as ps, sborka_schet, sborka_zagruzka as sz
from test_kontr_pr_k29_summa import _summa

SOSTAV = [("d1", 1.0), ("d2", 0.5), ("w1", 1.0), ("r1", 0.25)]


def _var(tmp_path, dividendy_chlenov=False, sostav=SOSTAV):
    imena = sorted({i for i, _ in sostav})
    var = K.napisat(tmp_path / "var", *(K.karta(i, dividendy=dividendy_chlenov) for i in imena),
                    K.sborka("sb", [K.chlen(i, "S1", w) for i, w in sostav], [K.chlen(i, "S2", w) for i, w in sostav]))
    return sz.zagruzit(var / "sb.json")


def _sravnit(ist, sb, rez, div):
    for e in K.ES:
        for sid in ("S1", "S2"):
            ref = _summa(ist, getattr(sb, sid), e, div)
            for t in K.BUM3:
                r = getattr(rez[e], sid).ryady[t]
                assert np.allclose(r["net"], ref[t]["net"].values, rtol=1e-12, atol=1e-15) and np.allclose(r["poz"], ref[t]["poz"].values, atol=1e-15)


@pytest.mark.parametrize("div", [False, True])
def test_chetyre_chlena_raznyh_tf_den_blokov_dva_opredeleniya_dva_ispolneniya(tmp_path, div):
    sb = _var(tmp_path)
    ist = K.ist_mira()
    rez = K.schitat(ist, sb, div)
    assert {c.variant.den for c in sb.S1} == {"fajl", "osnovnaya"} and {c.variant.S1.tf_signala for c in sb.S1} == {"1d", "1w", "10m"}
    _sravnit(ist, sb, rez, div)
    assert all(len(getattr(rez[e], s).sdelki) > 10 for e in K.ES for s in ("S1", "S2"))


def test_opredeleniya_dayut_raznye_chisla_a_json_chlena_na_nih_ne_vliyaet(tmp_path):
    ist = K.ist_mira()
    r0, r1 = K.schitat(ist, _var(tmp_path / "a"), False), K.schitat(ist, _var(tmp_path / "b"), True)
    assert not np.allclose(r0[0].S1.ryady["SBER"]["net"], r1[0].S1.ryady["SBER"]["net"])                      # без дивидендов и с ними — разные ряды
    for div in (False, True):
        a, b = K.schitat(ist, _var(tmp_path / "c", False), div), K.schitat(ist, _var(tmp_path / "d", True), div)           # `dividendy` в карточке члена не важно
        for e in K.ES:
            assert np.array_equal(a[e].S1.ryady["SBER"]["net"], b[e].S1.ryady["SBER"]["net"]) and a[e].S1.shest == b[e].S1.shest


def _kak_mutant(tmp_path, staroe, novoe, div, chleny_div):
    sb = _var(tmp_path, dividendy_chlenov=chleny_div, sostav=SOSTAV[:2] + SOSTAV[3:])
    ist, mut = K.ist_mira(), mutirovat(sborka_schet, staroe, novoe)
    from dataclasses import replace
    v = replace(sb, dividendy=div)
    pravilno = sborka_schet.schitat(ist, v, K.PER, S.stavka_const, K.ES, K.BUM3, ps.KOMISSIYA, False, "realizaciya", 0, "kalendarnaya")
    iz_mutanta = mut.schitat(ist, v, K.PER, S.stavka_const, K.ES, K.BUM3, ps.KOMISSIYA, False, "realizaciya", 0, "kalendarnaya")
    return pravilno, iz_mutanta


def test_mutant_chlen_s_drugim_ispolneniem_pojman(tmp_path):
    p, m = _kak_mutant(tmp_path, "ry[t] = slozhit_bumagu([(c.ves, x[e][0][t]) for c, x in zip(chleny, rez)])",
                       "ry[t] = slozhit_bumagu([(c.ves, x[1 - e][0][t]) for c, x in zip(chleny, rez)])", False, False)
    assert not np.array_equal(p[0].S1.ryady["SBER"]["net"], m[0].S1.ryady["SBER"]["net"])


@pytest.mark.parametrize("div", [False, True])
def test_mutant_chlen_s_drugim_opredeleniem_dividendov_pojman(tmp_path, div):
    p, m = _kak_mutant(tmp_path, "c, c.strategiya, es, per, bumagi, comm, yakor, razgon, nach, v.dividendy)", "c, c.strategiya, es, per, bumagi, comm, yakor, razgon, nach, c.variant.dividendy)",
                       div, not div)
    assert not np.array_equal(p[0].S1.ryady["SBER"]["net"], m[0].S1.ryady["SBER"]["net"])


def _isportit(b10, posle):
    """Копия 10-минуток, где все бары после `posle` умножены на случайные множители."""
    rng = np.random.default_rng(5)
    out = {}
    for t, df in b10.items():
        d = df.copy()
        m = (d["datetime"] > posle).values
        f = np.exp(rng.normal(0, 0.03, m.sum()))
        for c in ("open", "high", "low", "close"):
            d.loc[m, c] = d.loc[m, c].values * f
        out[t] = d
    return out


def test_chestnost_porcha_budushchego_ne_menyaet_proshlyh_ryadov_sborki(tmp_path):
    sb = _var(tmp_path)
    tfd, ind, b10 = K.mir()
    cut = pd.Timestamp("2019-07-05 23:59")                                          # конец пятницы: недельный бар члена `w1` закрыт
    r0, r1 = K.schitat(K.ist_mira(), sb), K.schitat(K.ist_mira(_isportit(b10, cut)), sb)
    izmenilos = 0
    for e in K.ES:
        for sid in ("S1", "S2"):
            for t in K.BUM3:
                a, b = getattr(r0[e], sid).ryady[t], getattr(r1[e], sid).ryady[t]
                do = a["dni"] <= np.datetime64("2019-07-05")
                assert np.array_equal(a["dni"][do], b["dni"][b["dni"] <= np.datetime64("2019-07-05")])
                for k in ("net", "poz", "kom"):
                    assert np.array_equal(a[k][do], b[k][b["dni"] <= np.datetime64("2019-07-05")]), (e, sid, t, k)
                izmenilos += not np.array_equal(a["net"][~do], b["net"][~(b["dni"] <= np.datetime64("2019-07-05"))])
    assert izmenilos > 0                                                            # проба не пустая: после порчи ряды правда другие
