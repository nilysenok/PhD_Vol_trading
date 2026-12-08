"""K61: `razryv_otkr.tolpa` — известные ответы на синтетике (17 бумаг, окно 20, σ бумаг разные): в людный день (n > `maks_signalov`) сделки по `brat` сигналам с наибольшим |z| (у S1 и у S2),
в дни n ≤ `maks_signalov` — поведение прежнее; ничья по |z| — по алфавиту тикера; прочие отборы (`zapas_do_celi`) — после выбора, невыбранные не заменяют выбывших."""
import pytest

import kontr_pr_k49 as T49
import kontr_pr_k51 as T
import kontr_pr_k61 as H
from moex_volatility.kontr.pravila import vnutridnevnye as vn, tolpa as tl

B = H.BUMAGI


def pr(brat=None, sid="S1", maks=5, **kw):
    kw = {"tolpa": {"brat": brat}, **kw} if brat is not None else kw
    return T49.pravila(sid=sid, **{**T.blok20(), "maks_signalov": maks, **kw})


def z7(*z):
    return {t: x for t, x in zip(B, z)}


@pytest.mark.parametrize("sid", ["S1", "S2"])
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("brat", [1, 2, 3, 5])
def test_lyudnyj_den_sdelki_po_sil_nejshim_signalam(sid, e, brat):
    z = z7(3.1, 3.5, 2.9, 3.3, 3.0, 3.4, 3.2)                                      # n = 7 > 5; порядок |z|: B[1] > B[5] > B[3] > B[6] > B[0] > B[4] > B[2]
    dd = H.mir(z)
    assert H.torg(dd, pr(sid=sid), e) == {}                                         # без поля в людный день сделок нет
    ozh = {B[i]: 1.0 for i in (1, 5, 3, 6, 0)[:brat]}
    assert H.torg(dd, pr(brat, sid), e) == ozh


@pytest.mark.parametrize("sid", ["S1", "S2"])
def test_ne_lyudnyj_den_povedenie_prezhnee(sid):
    """n = 5 = maks_signalov (не больше) и n = 3: сделки по всем сигналам, как без поля."""
    for z in (z7(3.1, 3.5, 2.9, 3.3, 3.0), z7(3.1, 3.5, 2.9)):
        dd = H.mir(z)
        assert H.torg(dd, pr(1, sid)) == H.torg(dd, pr(sid=sid)) == {t: 1.0 for t in z}


def test_lyudnyj_den_granica_n_ravno_maks_plus_1():
    dd = H.mir(z7(3.1, 3.5, 2.9, 3.3, 3.0, 3.4))                                  # n = 6 > 5
    assert H.torg(dd, pr(1)) == {B[1]: 1.0}
    assert H.torg(dd, pr(1, maks=6)) == {B[i]: 1.0 for i in range(6)}              # maks_signalov = 6: день не людный


def test_nichya_po_alfavitu_tikera():
    z = {t: 3.0 for t in B[:7]}
    dd = H.mir(z)
    assert H.torg(dd, pr(2)) == {t: 1.0 for t in sorted(B[:7])[:2]}


def test_rang_po_z_a_ne_po_razmeru_razryva():
    """У B[0] σ большая (amp 6): разрыв в цене самый большой при |z| = 2,0; у B[7] σ малая (amp 0,2): разрыв самый малый при |z| = 3,0. Сильнейший — по |z|: B[7]."""
    z = z7(2.0, 1.6, 1.7, 1.8, 1.9, 1.6, 1.7, 3.0)
    amp = {B[0]: 6.0, B[7]: 0.2}
    dd = H.mir(z, amp)
    for sid in ("S1", "S2"):
        assert H.torg(dd, pr(1, sid)) == {B[7]: 1.0}


def test_znak_razryva_ne_vliyaet_na_rang():
    z = z7(3.1, 3.5, 2.9, 3.3, 3.0, 3.4, 3.2)
    dd = H.mir(z, storona={B[1]: 1, B[5]: 1})                                       # две сильнейшие — короткие
    assert H.torg(dd, pr(2)) == {B[1]: -1.0, B[5]: -1.0}


def test_prochie_otbory_posle_vybora_nevybrannye_ne_zamenyayut():
    """B[7] (|z| = 3,0, σ малая) выбрана, но её запас до цели (≈ 0,3 %) меньше `zapas_do_celi` 0,5: сделок нет — следующая по рангу бумага её не заменяет."""
    z = z7(2.0, 1.6, 1.7, 1.8, 1.9, 1.6, 1.7, 3.0)
    dd = H.mir(z, {B[0]: 6.0, B[7]: 0.2})
    assert H.torg(dd, pr(1)) == {B[7]: 1.0}                                         # без запаса — B[7]
    assert H.torg(dd, pr(1, zapas_do_celi=0.5)) == {}                                # с запасом — никого; B[0] (|z| = 2,0) не вступает
    assert H.torg(dd, pr(2, zapas_do_celi=0.5)) == {B[0]: 1.0}                       # brat = 2: B[7], B[0]; B[7] отсеяна запасом — остаётся B[0]


def test_bez_bumag_isklyuchennaya_vhodit_v_rang_i_ne_zamenyaetsya():
    dd = H.mir(z7(3.1, 3.5, 2.9, 3.3, 3.0, 3.4, 3.2))
    assert H.torg(dd, pr(2, bez_bumag=[B[1]])) == {B[5]: 1.0}                       # B[1] сильнейшая и выбрана, но исключена; B[3] её не заменяет
    assert H.torg(dd, pr(2, bez_bumag=[B[0]])) == {B[1]: 1.0, B[5]: 1.0}


def test_z_tot_zhe_kod_chto_sila_z():
    """Ряд z `tolpa.z_ryada` равен z сигнала `sila = z` (окно 20): сделка по порогу появляется ровно при |z| > porog."""
    dd = H.mir({B[0]: 2.0})
    ist = T.istochnik(dd)
    vh = ist.ryad("10m", "osnovnaya", B[0], False, "osnovnaya")
    d = vn.Dni(vh)
    assert tl.z_ryada(vh, d)[-1] == pytest.approx(-2.0, rel=1e-9)
    assert H.torg(dd, pr(None, porog=1.99)) == {B[0]: 1.0} and H.torg(dd, pr(None, porog=2.01)) == {}


def test_tolpa_vmeste_s_polyami_ar01():
    """Вместе с `porog_storon`, `zapas_do_celi`, `ili`: выбор по |z| среди сигналов с порогами сторон; короткая с наибольшим |z| выбрана и торгует."""
    z = z7(3.1, 3.5, 2.9, 3.3, 3.0, 3.4, 3.2)
    dd = H.mir(z, storona={B[1]: 1})
    assert H.torg(dd, pr(1, porog_storon={"dlinnye": 2.5, "korotkie": 2.0}, zapas_do_celi=0.3, ili={"sila": "polosa_doh", "okno": 20, "porog": 2.0})) == {B[1]: -1.0}
