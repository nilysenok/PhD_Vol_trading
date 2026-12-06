"""K24, G5 (урок K22): недельный ряд зависит от дневного ряда бумаги (`den`, дивиденды) и календаря индекса того же `den`; варианты `1w` и `1d` на общем `Istochnik` в любом
порядке дают то же, что на свежем источнике (все упорядоченные пары из 6 вариантов). Мутант «недельный ряд кэшируется на источнике без `den` и дивидендов» ловится."""
import itertools

import numpy as np
import pytest

import kontr_pr_k24 as K
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import nedelya, signaly, variant

SOB = {K.T: [(np.datetime64(d, "D"), 3.0) for d in ("2019-05-15", "2019-07-17")]}
B10 = S.bary_10m(150, seed=4, start="2019-03-04", bumagi=(K.T,), sigma=0.002)
TFD, IND = S.vse_tf(B10), S.indeks_iz_10m(B10)


def ist_nov():
    return signaly.Istochnik(lambda tf: TFD[tf], lambda tf: IND[tf], SOB)


def den1(tf, okno=5):
    s = {"tf_signala": tf, "vhod": {"okno": okno, "porog": 0.6}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 10}}
    return variant.iz_slovarya({"id": "n", "S1": s, "S2": s}).S1


VARIANTY = {                                       # имя: (набор правил, div, den)
    "w_fajl": (den1("1w"), False, "fajl"),
    "w_osn": (den1("1w"), False, "osnovnaya"),
    "w_fajl_div": (den1("1w"), True, "fajl"),
    "w_osn_div": (den1("1w"), True, "osnovnaya"),
    "w_fajl_okno8": (den1("1w", 8), False, "fajl"),
    "d_osn_div": (den1("1d", 8), True, "osnovnaya"),
}
PARY = list(itertools.permutations(sorted(VARIANTY), 2))


def schet(ist, imya):
    p, div, den = VARIANTY[imya]
    return signaly.gotovit(ist, K.T, "S1", p, div, den)


def ravny(a, b):
    return (np.array_equal(a.sig, b.sig) and np.allclose(a.zz, b.zz, equal_nan=True) and np.array_equal(a.vyh, b.vyh)
            and np.allclose(a.sila, b.sila) and np.allclose(a.c, b.c))


def test_varianty_razlichayutsya():
    """Контроль: варианты действительно дают разные ряды (иначе сравнение «одно = одно» ничего не доказывает), и у каждого есть вход."""
    nab = {k: schet(ist_nov(), k) for k in VARIANTY}
    assert all((x.sig != 0).any() for x in nab.values())
    for a, b in (("w_fajl", "w_osn"), ("w_fajl", "w_fajl_div"), ("w_osn", "w_osn_div"), ("w_fajl", "w_fajl_okno8"), ("w_fajl", "d_osn_div")):
        assert not ravny(nab[a], nab[b]), (a, b)


@pytest.mark.parametrize("pervyj,vtoroj", PARY)
def test_poryadok_ne_menyaet_nedelnyj_signal_na_tom_zhe_istochnike(pervyj, vtoroj):
    ozh = schet(ist_nov(), vtoroj)
    ist = ist_nov()
    schet(ist, pervyj)
    assert ravny(schet(ist, vtoroj), ozh)


@pytest.mark.parametrize("poryadok", ["pryamoj", "obratnyj"])
def test_vse_varianty_podryad(poryadok):
    imena = sorted(VARIANTY, reverse=poryadok == "obratnyj")
    ist = ist_nov()
    for imya in imena:
        assert ravny(schet(ist, imya), schet(ist_nov(), imya)), imya


def _staryj_nedelya(ist, vh, p, den):
    """Дефектная версия: недельный ряд кэшируется на источнике один раз — без `den` и дивидендной поправки в ключе."""
    k = ist.__dict__.setdefault("_ned_staryj", {})
    if "r" not in k:
        df, cr, kp = nedelya.postroit(vh, ist.indeks("1d", p.sessii, den))
        r = signaly.Ryad(df, "1w")
        r.craw = cr
        k["r"] = (r, kp)
    r, kp = k["r"]
    return (r, *nedelya.otobrazhenie(vh.n, kp))


def test_mutant_klyuch_bez_den_i_dividendov_lovitsya(monkeypatch):
    monkeypatch.setattr(signaly, "_nedelya", _staryj_nedelya)
    raznyh = 0
    for pervyj, vtoroj in PARY:
        ozh = schet(ist_nov(), vtoroj)
        ist = ist_nov()
        schet(ist, pervyj)
        raznyh += not ravny(schet(ist, vtoroj), ozh)
    assert raznyh >= 10
