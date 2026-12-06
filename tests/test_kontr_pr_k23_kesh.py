"""K23, G5 (урок K22): результат варианта не зависит от того, какие варианты считали раньше на том же `signaly.Istochnik`. Новые ряды (корзина g, x двух баз)
зависят от группировки, `beta_okno`, ТФ и сессий — всё это в ключах кэша. Все упорядоченные пары вариантов (новые базы × группировки × `beta_okno` × прежние базы)
на общем источнике дают то же, что на свежем; мутант «ключ без группировки» ловится. Синтетика, сети нет."""
import itertools

import numpy as np
import pytest

from moex_volatility.kontr.pravila import signaly
from test_kontr_pr_k22_kesh import T, ist_nov, pr, sravnit

BAZY = {
    "bg_otr60": lambda: pr("ostatok_beta_gruppy", gruppy="otrasli", beta_okno=60),
    "bg_otr120": lambda: pr("ostatok_beta_gruppy", gruppy="otrasli", beta_okno=120),
    "bg_vse60": lambda: pr("ostatok_beta_gruppy", gruppy="vse", beta_okno=60),
    "dva_otr60": lambda: pr("ostatok_dva", gruppy="otrasli", beta_okno=60),
    "dva_otr120": lambda: pr("ostatok_dva", gruppy="otrasli", beta_okno=120),
    "dva_vse60": lambda: pr("ostatok_dva", gruppy="vse", beta_okno=60),
    "gr_otr": lambda: pr("otnositelno_gruppy", gruppy="otrasli"),
    "gr_vse": lambda: pr("otnositelno_gruppy", gruppy="vse"),
    "beta60": lambda: pr("ostatok_beta", beta_okno=60),
    "indeks": lambda: pr("otnositelno_indeksa"),
}
PARY = [(a, b) for a, b in itertools.permutations(sorted(BAZY), 2)]


def test_ozhidaniya_ne_pustye_i_bazy_razlichayutsya():
    """Эталон даёт входы у каждой базы, и ряды z у разных баз/группировок/окон различны — иначе сравнение «одно = то же» ничего не доказывает."""
    zz = {}
    for imya, f in BAZY.items():
        n = signaly.gotovit(ist_nov(), T, "S1", f())
        assert (n.sig != 0).any(), imya
        zz[imya] = n.zz
    for a, b in itertools.combinations(sorted(zz), 2):
        assert not np.allclose(zz[a], zz[b], equal_nan=True), (a, b)


@pytest.mark.parametrize("pervyj,vtoroj", PARY)
def test_porjadok_ne_menyaet_signal_na_tom_zhe_istochnike(pervyj, vtoroj):
    ozh = signaly.gotovit(ist_nov(), T, "S1", BAZY[vtoroj]())
    ist = ist_nov()
    signaly.gotovit(ist, T, "S1", BAZY[pervyj]())
    sravnit(signaly.gotovit(ist, T, "S1", BAZY[vtoroj]()), ozh)


@pytest.mark.parametrize("poryadok", ["pryamoj", "obratnyj"])
@pytest.mark.parametrize("sid", ["S1", "S2"])
def test_vse_bazy_podryad_na_odnom_istochnike(poryadok, sid):
    imena = sorted(BAZY) if poryadok == "pryamoj" else sorted(BAZY, reverse=True)
    ist = ist_nov()
    for imya in imena:
        sravnit(signaly.gotovit(ist, T, sid, BAZY[imya]()), signaly.gotovit(ist_nov(), T, sid, BAZY[imya]()))


def test_mutant_klyuch_bez_gruppirovki_lovitsya(monkeypatch):
    """Ключи кэша ряда без имени группировки (`otrasli`/`vse`) и без `beta_okno`: хотя бы одна пара «первым другая группировка» даёт чужой x."""
    ish = signaly.Ryad.kesh

    def mutant(self, key, fn):
        return ish(self, tuple(k for k in key if k not in ("otrasli", "vse")), fn)
    monkeypatch.setattr(signaly.Ryad, "kesh", mutant)
    rashozhdenij = 0
    for pervyj, vtoroj in PARY:
        ozh = signaly.gotovit(ist_nov(), T, "S1", BAZY[vtoroj]())
        ist = ist_nov()
        signaly.gotovit(ist, T, "S1", BAZY[pervyj]())
        f = signaly.gotovit(ist, T, "S1", BAZY[vtoroj]())
        rashozhdenij += not (np.array_equal(f.sig, ozh.sig) and np.allclose(f.zz, ozh.zz, equal_nan=True))
    assert rashozhdenij >= 6


def test_mutant_klyuch_bez_beta_okna_lovitsya(monkeypatch):
    ish = signaly.Ryad.kesh

    def mutant(self, key, fn):
        return ish(self, tuple(k for k in key if k not in (60, 120)), fn)
    monkeypatch.setattr(signaly.Ryad, "kesh", mutant)
    rashozhdenij = 0
    for pervyj, vtoroj in (("bg_otr60", "bg_otr120"), ("bg_otr120", "bg_otr60"), ("dva_otr60", "dva_otr120"), ("dva_otr120", "dva_otr60")):
        ozh = signaly.gotovit(ist_nov(), T, "S1", BAZY[vtoroj]())
        ist = ist_nov()
        signaly.gotovit(ist, T, "S1", BAZY[pervyj]())
        f = signaly.gotovit(ist, T, "S1", BAZY[vtoroj]())
        rashozhdenij += not np.allclose(f.zz, ozh.zz, equal_nan=True)
    assert rashozhdenij >= 3
