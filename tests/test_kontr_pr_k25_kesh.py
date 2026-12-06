"""K25, G6 (урок K22): ряды оценки `rang` не кэшируются (оценка считается заново из аргументов; общий кэш — только `Ryad.kesh` фильтров с полными ключами). Варианты
на общем `Istochnik` в любом порядке дают то же, что на свежем (все упорядоченные пары из 9 вариантов: `den`, дивиденды, `sila`, `sila_okno`, `okno`, фильтры).
Мутант «оценка кэшируется на источнике по (бумага, бар) без `okno`, `sila_okno`, `sila`, дивидендов и `den`» ловится."""
import itertools

import numpy as np
import pytest

import kontr_pr_k25 as K
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import rang_schet, signaly

TIK3 = ("AFLT", "ALRS", "HYDR", "IRAO")
SOB = {t: [(np.datetime64(d, "D"), 3.0) for d in ("2019-05-15", "2019-07-17")] for t in TIK3}
B10 = S.bary_10m(160, seed=4, start="2019-03-04", bumagi=TIK3, sigma=0.003)
TFD, IND = S.vse_tf(B10), S.indeks_iz_10m(B10)
FIL = {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 5}, "obem": {"min_obem": {"okno": 5, "doli": 0.3}}}


def ist_nov():
    return signaly.Istochnik(lambda tf: TFD[tf], lambda tf: IND[tf], SOB)


def rd(sid, okno=1, sila_okno=5):
    return K.rang_d(sid, okno=okno, n=2, sila_okno=sila_okno)


VARIANTY = {                                         # имя: (sid, rang, фильтры, div, den)
    "z_fajl": ("S1", rd("S1"), {}, False, "fajl"),
    "z_osn": ("S1", rd("S1"), {}, False, "osnovnaya"),
    "z_fajl_div": ("S1", rd("S1"), {}, True, "fajl"),
    "z_osn_div": ("S1", rd("S1"), {}, True, "osnovnaya"),
    "z_okno2": ("S1", rd("S1", okno=2), {}, False, "fajl"),
    "z_sila8": ("S1", rd("S1", sila_okno=8), {}, False, "fajl"),
    "polosa_fajl": ("S2", rd("S2"), {}, False, "fajl"),
    "polosa_sila8_osn_div": ("S2", rd("S2", sila_okno=8), {}, True, "osnovnaya"),
    "z_filtry_osn_div": ("S1", rd("S1", okno=2), FIL, True, "osnovnaya"),
}
PARY = list(itertools.permutations(sorted(VARIANTY), 2))


def schet(ist, imya, modul=rang_schet):
    sid, rang, fil, div, den = VARIANTY[imya]
    p = K.pravila(sid, rang=rang, **fil)
    return [(L, sorted(est), sorted(v)) for L, est, v in modul.sostav(ist, sid, p, TIK3, div, den)]


def test_varianty_razlichayutsya_i_est_pokupki():
    """Контроль: варианты дают разные составы (иначе «одно = одно» ничего не доказывает), у каждого есть покупки."""
    s = {k: schet(ist_nov(), k) for k in VARIANTY}
    assert all(any(v for _, _, v in x) for x in s.values())
    for a, b in (("z_fajl", "z_osn"), ("z_fajl", "z_fajl_div"), ("z_fajl", "z_okno2"), ("z_fajl", "z_sila8"), ("z_fajl", "polosa_fajl"), ("z_okno2", "z_filtry_osn_div")):
        assert s[a] != s[b], (a, b)


@pytest.mark.parametrize("pervyj,vtoroj", PARY)
def test_poryadok_ne_menyaet_sostav_na_tom_zhe_istochnike(pervyj, vtoroj):
    ozh = schet(ist_nov(), vtoroj)
    ist = ist_nov()
    schet(ist, pervyj)
    assert schet(ist, vtoroj) == ozh


@pytest.mark.parametrize("obratnyj", [False, True])
def test_vse_varianty_podryad_i_pozicii(obratnyj):
    imena = sorted(VARIANTY, reverse=obratnyj)
    ist = ist_nov()
    for imya in imena:
        assert schet(ist, imya) == schet(ist_nov(), imya), imya


def test_mutant_kesh_otsenki_bez_polnogo_klyucha_lovitsya():
    import types
    rs_mut = K.mutirovat(rang_schet, "ocen[t] = rg.ocenka_z(ryady[t].c, k, k0, r.sila_okno)",
                         "ocen[t] = ist.__dict__.setdefault('_oc', {}).setdefault((t, k), rg.ocenka_z(ryady[t].c, k, k0, r.sila_okno))")
    assert isinstance(rs_mut, types.ModuleType)
    rashozhdenij = 0
    for pervyj, vtoroj in PARY:
        ist = ist_nov()
        schet(ist, pervyj, rs_mut)
        rashozhdenij += int(schet(ist, vtoroj, rs_mut) != schet(ist_nov(), vtoroj))
    assert rashozhdenij > 0
