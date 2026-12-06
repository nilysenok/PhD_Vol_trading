"""K28, G7 (урок K22): блоки `nochnoj` и `razryv_otkr` ничего не кэшируют на общем источнике — дни, оценки, допуск и позиции считаются заново из рядов `ist.ryad("10m", …, div, den)` (кэш рядов и
фильтров — с полными ключами). Варианты на общем `Istochnik` в любом порядке дают то же, что на свежем (все упорядоченные пары из восьми вариантов: блок, `sila`, исполнение выхода, `cel`,
время, дивиденды, фильтр рынка). Мутант «допуск кэшируется на источнике по тикеру без настроек фильтров» ловится."""
import itertools

import numpy as np
import pytest

import kontr_pr_k28 as K
from moex_volatility.kontr.pravila import nochnoj, razryv_otkr, signaly, vnutridnevnye as vn
from test_kontr_pr_k28_chestnost import sluchajnye_dni, sluchajnyj_indeks

TIK3 = ("AFLT", "ALRS", "HYDR")
DNI = {t: K.df_iz(sluchajnye_dni(20 + i, 50)) for i, t in enumerate(TIK3)}
IND = K.indeks_df(50, sluchajnyj_indeks(7, 50))
SOB = {t: [(np.datetime64(d, "D"), 1.0) for d in ("2015-01-21", "2015-02-04", "2015-02-18")] for t in TIK3}
RYNOK = {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 3}}

VARIANTY = {                  # имя: (блок, модуль, sid, blok, div, фильтры)
    "nj_z": ("nochnoj", nochnoj, "S1", K.nj(porog=0.5), False, {}),
    "nj_z_div": ("nochnoj", nochnoj, "S1", K.nj(porog=0.5), True, {}),
    "nj_polosa_bar": ("nochnoj", nochnoj, "S2", K.nj("polosa", porog=0.5, vyhod="bar", vyhod_vremya="10:40"), False, {}),
    "nj_z_rynok": ("nochnoj", nochnoj, "S1", K.nj(porog=0.5), True, RYNOK),
    "ro_z": ("razryv_otkr", razryv_otkr, "S1", K.ro(porog=0.5), False, {}),
    "ro_z_cel_div": ("razryv_otkr", razryv_otkr, "S1", K.ro(porog=0.5, cel=0.5), True, {}),
    "ro_polosa_vremya": ("razryv_otkr", razryv_otkr, "S2", K.ro("polosa", porog=0.5, vyhod_vremya="11:00"), False, {}),
    "ro_z_rynok": ("razryv_otkr", razryv_otkr, "S1", K.ro(porog=0.5), False, RYNOK),
}
PARY = list(itertools.permutations(sorted(VARIANTY), 2))


def ist_nov():
    return signaly.Istochnik(lambda tf: dict(DNI), lambda tf: IND, SOB)


def schet(ist, imya):
    imya_bl, modul, sid, blok, div, fil = VARIANTY[imya]
    p = K.pravila(imya_bl, blok, sid, **fil)
    x = modul.baru(ist, sid, p, (0, 1), TIK3, K.COMM, 0, div, "osnovnaya", {t: (0, 600) for t in TIK3})
    return [(e, t, x[0][e][t].tolist(), x[1][e][t].tolist(), x[2][e][t].tolist()) for e in (0, 1) for t in TIK3]


def test_varianty_razlichayutsya_i_est_sdelki():
    """Контроль: у каждого варианта есть позиции, и варианты, различающиеся одной настройкой, дают разные результаты (иначе «одно = одно» ничего не доказывает)."""
    s = {k: schet(ist_nov(), k) for k in VARIANTY}
    assert all(any(any(x != 0 for x in r[2]) for r in v) for v in s.values())
    for a, b in (("nj_z", "nj_z_div"), ("nj_z_div", "nj_z_rynok"), ("ro_z", "ro_z_rynok"), ("ro_z", "ro_z_cel_div"), ("nj_z", "nj_polosa_bar"), ("ro_z", "ro_polosa_vremya")):
        assert s[a] != s[b], (a, b)


@pytest.mark.parametrize("pervyj,vtoroj", PARY)
def test_poryadok_ne_menyaet_rezultat_na_tom_zhe_istochnike(pervyj, vtoroj):
    ozh = schet(ist_nov(), vtoroj)
    ist = ist_nov()
    schet(ist, pervyj)
    assert schet(ist, vtoroj) == ozh


def test_mutant_kesh_dopuska_po_tikeru_lovitsya(monkeypatch):
    """Допуск, закэшированный на источнике по тикеру (без настроек фильтров): после варианта без фильтра вариант с рынком берёт чужую маску — результат расходится со свежим."""
    nast, kesh = vn.dopusk, {}

    def s_keshem(ist, vh, tiker, p, div, den):
        k = (id(ist), tiker)
        if k not in kesh:
            kesh[k] = nast(ist, vh, tiker, p, div, den)
        return kesh[k]
    svezhij = schet(ist_nov(), "nj_z_rynok")
    monkeypatch.setattr(vn, "dopusk", s_keshem)
    ist = ist_nov()
    schet(ist, "nj_z")
    assert schet(ist, "nj_z_rynok") != svezhij
