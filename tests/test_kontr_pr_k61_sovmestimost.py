"""K61: новые поля работают вместе с базой AR01 (`ves.mnozhitel`, `ves.posle`, `zapas_do_celi`, `porog_storon`, `zapret_korotkih`, `ili`, `maks_signalov`) и между собой: n — по порогам сторон `porog_storon`
и условию `ili` (как у `maks_signalov`); `dobor` набор сделок не меняет; `tolpa` выбирает среди сигналов базы."""
import pytest

import kontr_pr_k49 as T49
import kontr_pr_k51 as T
import kontr_pr_k56 as H56
import kontr_pr_k61 as H

B = H.BUMAGI
POSLE = {"ishod": "ubytok", "dnej": 2, "koef": 0.5}
VES = {"mnozhitel": 2.6, "posle": POSLE}
AR01 = dict(porog_storon={"dlinnye": 2.5, "korotkie": 2.0}, zapret_korotkih=True, zapas_do_celi=0.3, ili={"sila": "polosa_doh", "okno": 20, "porog": 2.0}, maks_signalov=5)
DOB = {"shag": 0.5, "dolya": 0.3}


def p(sid="S1", **kw):
    return T49.pravila(sid=sid, pr_kw={"ves": VES}, **{**T.blok20(), **AR01, **kw})


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("sid", ["S1", "S2"])
def test_dobor_v_baze_ar01_ne_menyaet_nabor_sdelok(e, sid):
    dd = H.mir(H.tikery_po_z([3.1, 3.5, 2.9, 3.3]), storona={B[1]: 1})
    baza = H.torg(dd, p(sid), e)
    assert baza == {B[0]: 1.0, B[1]: -1.0, B[2]: 1.0, B[3]: 1.0}
    assert H.torg(dd, p(sid, dobor=DOB), e) == baza


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("sid", ["S1", "S2"])
def test_tolpa_v_baze_ar01_vybiraet_sredi_signalov_bazy(e, sid):
    z = H.tikery_po_z([3.1, 3.5, 2.9, 3.3, 3.0, 3.4, 3.2])
    dd = H.mir(z, storona={B[5]: 1})
    assert H.torg(dd, p(sid), e) == {}
    assert H.torg(dd, p(sid, tolpa={"brat": 2}), e) == {B[1]: 1.0, B[5]: -1.0}


def test_chislo_signalov_po_porogam_storon_dlya_lyudnogo_dnya():
    """Шестой сигнал — длинная с |z| = 2,2 < 2,5 (порог покупки): сигналом не считается, n = 5 — день не людный, все пять торгуют; при длинной с z = 2,6 n = 6 — людный день."""
    sil = [3.1, 3.5, 2.9, 3.3, 3.0]
    assert H.torg(H.mir(H.tikery_po_z(sil + [2.2])), p(tolpa={"brat": 1})) == {t: 1.0 for t in B[:5]}
    assert H.torg(H.mir(H.tikery_po_z(sil + [2.6])), p(tolpa={"brat": 1})) == {B[1]: 1.0}


def test_tolpa_s_dobor_vmeste_i_ves_posle():
    z = H.tikery_po_z([3.1, 3.5, 2.9, 3.3, 3.0, 3.4, 3.2])
    dd = H.mir(z)
    assert H.torg(dd, p(tolpa={"brat": 3}, dobor=DOB)) == H.torg(dd, p(tolpa={"brat": 3})) == {B[1]: 1.0, B[5]: 1.0, B[3]: 1.0}


def test_tolpa_na_serii_dnej_s_posle_dni_nachislyayutsya_nezavisimo():
    """Людный день после двух убыточных: `posle` уменьшает вес выбранных сделок (комиссия строки = 2 · COMM · вес), выбор от веса не зависит."""
    dd = H56.seriya({**{t: [None, None, ("L", z)] for t, z in zip(B[:7], [3.1, 3.5, 2.9, 3.3, 3.0, 3.4, 3.2])}, **{t: ["L", "L", None] for t in B[7:9]}})
    x = H56.baru(dd, H56.p_ves({"mnozhitel": 1.0, "posle": POSLE}, maks_signalov=5, tolpa={"brat": 2}), H56.K.COMM)
    assert sorted(t for t in B if len(x[3][0][t][0]) and x[3][0][t][0][-1][0] // H56.NB - H56.D0 == 2) == sorted([B[1], B[5]])
    for t in (B[1], B[5]):
        assert round(float(x[3][0][t][0][-1][3]) / (2 * H56.K.COMM), 6) == 0.5
