"""K27, G7 (урок K22): блок `razryv_div` ничего не кэширует на общем источнике — события, решения и позиции считаются заново из рядов `ist.ryad(…, div, den)` (кэш рядов и фильтров —
с полными ключами). Варианты на общем `Istochnik` в любом порядке дают то же, что на свежем (все упорядоченные пары из восьми вариантов: `den`, дивиденды, выход, `cel`, `okno`, `sdvig`,
фильтры). Мутант «события кэшируются на источнике по тикеру без `den` и дивидендов» ловится."""
import itertools

import numpy as np
import pytest

import kontr_pr_k27 as K
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import razryv_div_schet, signaly

TIK3 = ("AFLT", "ALRS", "HYDR")
SOB = {t: [(np.datetime64(d, "D"), 3.0) for d in ("2019-04-17", "2019-05-15", "2019-06-12", "2019-07-17")] for t in TIK3}
B10 = S.bary_10m(160, seed=4, start="2019-03-04", bumagi=TIK3, sigma=0.003)
TFD, IND = S.vse_tf(B10), S.indeks_iz_10m(B10)
FIL = {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 5}}
ZERO = {"min_dolya": 0.0, "min_razryv": -100.0}        # решение на каждой выплате: варианты различаются результатом, а не отсутствием сделок

VARIANTY = {                                         # имя: (razryv, фильтры, div, den)
    "uroven_fajl": (K.rd(**ZERO), {}, False, "fajl"),
    "uroven_osn": (K.rd(**ZERO), {}, False, "osnovnaya"),
    "uroven_fajl_div": (K.rd(**ZERO), {}, True, "fajl"),
    "uroven_osn_div": (K.rd(**ZERO), {}, True, "osnovnaya"),
    "cel_polovina": (K.rd(cel=0.5, **ZERO), {}, False, "fajl"),
    "srednyaya_okno5": (K.rd("srednyaya", okno=5, **ZERO), {}, False, "fajl"),
    "sdvig2_osn_div": (K.rd(sdvig=2, **ZERO), {}, True, "osnovnaya"),
    "filtr_osn_div": (K.rd(**ZERO), FIL, True, "osnovnaya"),
}
PARY = list(itertools.permutations(sorted(VARIANTY), 2))


def ist_nov():
    return signaly.Istochnik(lambda tf: TFD[tf], lambda tf: IND[tf], SOB)


def schet(ist, imya, modul=None):
    razryv, fil, div, den = VARIANTY[imya]
    p = K.pravila(razryv=razryv, max_bar=8, **fil)
    pos, gro, kom, sd = K.baru(ist, p, 160, div=div, den=den, modul=modul, bumagi=TIK3)
    return [(e, t, pos[e][t].tolist(), gro[e][t].tolist(), kom[e][t].tolist()) for e in (0, 1) for t in TIK3]


def test_varianty_razlichayutsya_i_est_sdelki():
    """Контроль: варианты дают разные результаты (иначе «одно = одно» ничего не доказывает), у каждого есть позиции."""
    s = {k: schet(ist_nov(), k) for k in VARIANTY}
    assert all(any(any(x != 0 for x in r[2]) for r in v) for v in s.values())
    for a, b in (("uroven_fajl", "uroven_osn"), ("uroven_fajl", "uroven_fajl_div"), ("uroven_fajl", "cel_polovina"), ("uroven_fajl", "srednyaya_okno5"),
                 ("uroven_osn_div", "sdvig2_osn_div"), ("uroven_osn_div", "filtr_osn_div")):
        assert s[a] != s[b], (a, b)


@pytest.mark.parametrize("pervyj,vtoroj", PARY)
def test_poryadok_ne_menyaet_rezultat_na_tom_zhe_istochnike(pervyj, vtoroj):
    ozh = schet(ist_nov(), vtoroj)
    ist = ist_nov()
    schet(ist, pervyj)
    assert schet(ist, vtoroj) == ozh


def test_mutant_kesh_sobytij_po_tikeru_lovitsya(monkeypatch):
    """События, закэшированные на источнике по одному тикеру (без `den` и дивидендов): после варианта с `fajl` вариант с `osnovnaya` берёт чужое P0 — результат расходится со свежим."""
    nast = razryv_div_schet.sobytiya

    def s_keshem(ist, tiker, raw):
        k = ist.__dict__.setdefault("_k27", {})
        if tiker not in k:
            k[tiker] = nast(ist, tiker, raw)
        return k[tiker]
    monkeypatch.setattr(razryv_div_schet, "sobytiya", s_keshem)
    svezhij = schet(ist_nov(), "uroven_osn")
    ist = ist_nov()
    schet(ist, "uroven_fajl")
    assert schet(ist, "uroven_osn") != svezhij
