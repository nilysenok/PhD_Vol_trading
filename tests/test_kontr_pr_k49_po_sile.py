"""K49, `ves.po_sile`: размер сделки по силе сигнала s = |g| / σ (σ — 20 дней до D, как `sila = z`); известные ответы, порог стороны, умножение результата, комиссии и позиции, ошибки загрузки."""
import copy
import math

import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k49 as T
from moex_volatility.kontr.pravila import razryv_otkr, variant, ves_po_sile as vps, vnutridnevnye as vn

MAKS = lambda k: {"ves": {"po_sile": {"maks": k}}}
STUPEN = lambda ot, q: {"ves": {"po_sile": {"stupen": {"ot": ot, "mnozhitel": q}}}}


def razmer(s, pr_kw, storona=-1, **kw):
    """Размер (шестой элемент) единственной сделки дня D = 24 при |z| = s."""
    x = T.sd(T.ist(T.dni20(s, storona)), T.pravila(pr_kw=pr_kw, okno=20, **kw))
    assert len(x) == 1
    return x[0][5]


def test_sila_s_dayet_tot_zhe_z_chto_sila_z_okno_20():
    """Контроль известного ответа: |z| сигнала = s (σ посчитана циклом независимо)."""
    for s in (1.6, 1.95, 3.0):
        vh = T.ist(T.dni20(s)).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
        d = vn.Dni(vh)
        assert vps.sila(vh, d)[24] == pytest.approx(s, rel=1e-9)


@pytest.mark.parametrize("s,ozhid", [(1.95, 1.3), (3.0, 1.5), (1.6, 1.6 / 1.5), (2.25, 1.5), (2.2, 2.2 / 1.5)])
def test_maks_izvestnyj_otvet(s, ozhid):
    """p = 1,5: s / p = 1,3 при maks 1,5 → × 1,3; s / p = 2 → × 1,5 (потолок); s / p = 1,5 — ровно потолок."""
    assert razmer(s, MAKS(1.5)) == pytest.approx(ozhid, rel=1e-9)


@pytest.mark.parametrize("s,ozhid", [(2.0, 1.0), (2.99, 1.0), (3.0, 2.0), (3.01, 2.0), (4.5, 2.0)])
def test_stupen_granica_vklyuchena(s, ozhid):
    assert razmer(s, STUPEN(3.0, 2.0)) == pytest.approx(ozhid)


def test_stupen_granica_tochno_ravna_s0_vklyuchena():
    """Напрямую: s = s0 → q (граница включена), чуть ниже → 1."""
    ps = vps.PoSile(stupen=vps.Stupen(3.0, 2.0))
    assert vps.mnozhitel(ps, 3.0, 1.5) == 2.0 and vps.mnozhitel(ps, 3.0 - 1e-12, 1.5) == 1.0


def test_mnozhitel_pod_porogom_i_ne_opredelennaya_sila():
    ps = vps.PoSile(maks=1.5)
    assert vps.mnozhitel(ps, 1.0, 1.5) == 1.0 and vps.mnozhitel(ps, 1.49, 1.5) == 1.0       # s / p < 1 — размер не уменьшается
    assert vps.mnozhitel(ps, float("nan"), 1.5) == 1.0 and vps.mnozhitel(vps.PoSile(stupen=vps.Stupen(3.0, 2.0)), float("nan"), 1.5) == 1.0


def test_porog_storony_iz_porog_storon_a_ne_obshchij_porog():
    """Покупка — `dlinnye` 2,5, продажа — `korotkie` 2,0: один и тот же |z| = 3 даёт разный размер; общий `porog` 1,5 не используется."""
    ps = {"dlinnye": 2.5, "korotkie": 2.0}
    dl = razmer(3.0, MAKS(1.9), -1, porog_storon=ps)
    kr = razmer(3.0, MAKS(1.9), +1, porog_storon=ps)
    assert dl == pytest.approx(3.0 / 2.5) and kr == pytest.approx(1.5) and dl != kr
    assert razmer(3.0, MAKS(1.9), -1, porog=1.5, porog_storon=ps) == pytest.approx(3.0 / 2.5)      # без порога стороны — 1,9 (потолок)
    assert razmer(3.0, MAKS(1.9), -1) == pytest.approx(1.9)


def test_bez_po_sile_sdelki_pyatieltnye_a_s_po_sile_shestoj_element():
    p0 = T.pravila(okno=20)
    assert all(len(t) == 5 for t in T.sd(T.ist(T.dni20(3.0)), p0))
    assert [t[:5] for t in T.sd(T.ist(T.dni20(3.0)), T.pravila(pr_kw=MAKS(1.5), okno=20))] == T.sd(T.ist(T.dni20(3.0)), p0)


@pytest.mark.parametrize("pr_kw,m", [(MAKS(1.5), 1.3), (STUPEN(1.0, 2.0), 2.0), (STUPEN(9.0, 3.0), 1.0)])
@pytest.mark.parametrize("storona", [-1, 1])
def test_rezultat_komissiya_i_pozitsiya_umnozhayutsya_na_razmer(pr_kw, m, storona):
    """`razryv_otkr.baru`: позиция, доход, комиссия и столбцы дохода и комиссии сделок = размер × прежние (как у `ves.mnozhitel`)."""
    o = T.otkr(1.95, storona)
    dd = T.dni20(1.95, storona, T.pl(o, b3=(o, o, 0.9 * o, o)))                  # следующий день без разрыва — сигнала нет
    a = K.baru(T.ist(dd), T.pravila(okno=20), razryv_otkr)
    b = K.baru(T.ist(dd), T.pravila(pr_kw=pr_kw, okno=20), razryv_otkr)
    for e in (0, 1):
        for i in range(3):
            assert np.allclose(b[i][e]["AFLT"], m * a[i][e]["AFLT"], rtol=1e-12, atol=0), (e, i)
        x, y = a[3][e]["AFLT"][0], b[3][e]["AFLT"][0]
        assert len(x) == len(y) == 1 and np.allclose(y[:, :2], x[:, :2]) and np.allclose(y[:, 2:], m * x[:, 2:], rtol=1e-12)
    assert np.abs(a[0][0]["AFLT"]).max() == 1.0 and np.abs(b[0][0]["AFLT"]).max() == pytest.approx(m)


def test_proizvedenie_s_mnozhitelem_ves():
    """Размер по силе × `ves.mnozhitel` (последний — общий `ves.umnozhit` на дневных рядах): позиция сделки вместе = mnozhitel · m."""
    from moex_volatility.kontr.pravila import ves
    dd = T.dni20(1.95, -1, T.pl(100.0))
    p = T.pravila(pr_kw={"ves": {"mnozhitel": 2.0, "po_sile": {"maks": 1.5}}}, okno=20)
    x = K.baru(T.ist(dd), p, razryv_otkr)
    y = ves.umnozhit(x, p)
    assert np.abs(x[0][0]["AFLT"]).max() == pytest.approx(1.3) and np.abs(y[0][0]["AFLT"]).max() == pytest.approx(2.6)


def test_sigma_ne_vklyuchaet_den_d_i_bud_dni():
    """Размер дня D не зависит от баров после первого бара дня D и от следующих дней; зависит от истории (контроль)."""
    p = T.pravila(pr_kw=MAKS(1.5), okno=20)
    dd = T.dni20(1.95, -1, T.pl(100.0))
    ref = T.sd(T.ist(dd), p)[0]
    dd2 = copy.deepcopy(dd)
    dd2[24] = [dd[24][0]] + [(50.0, 200.0, 10.0, 77.0)] * 11
    dd2[25] = T.pl(1000.0)
    x = T.sd(T.ist(dd2), p)
    assert x[0][5] == ref[5] and x[0][:2] == ref[:2]
    dd3 = copy.deepcopy(dd)
    dd3[23] = T.pl(105.0)                                      # история σ изменилась — размер другой
    assert T.sd(T.ist(dd3), p)[0][5] != ref[5] or T.sd(T.ist(dd3), p) == []


def test_sluchajnye_dni_razmer_raven_nezavisimoj_formule():
    """Случайное блуждание 60 дней: s по всем дням = |ln(O / C(D−1))| / σ (цикл, ddof = 1, 20 доходностей до D−1)."""
    rng = np.random.default_rng(49)
    import kontr_pr_k48 as T48
    dd = T48.sluchajnye_dni(rng, 60)
    vh = T.ist(dd).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    d = vn.Dni(vh)
    s = vps.sila(vh, d)
    for k in range(21, 60):
        r = [math.log(d.cl[i] / d.cl[i - 1]) for i in range(k - 20, k)]
        m = sum(r) / 20
        sg = (sum((x - m) ** 2 for x in r) / 19) ** 0.5
        assert s[k] == pytest.approx(abs(math.log(vh.o[d.nach[k]] / d.cl[k - 1])) / sg, rel=1e-9), k
    assert np.isnan(s[:21]).all()


@pytest.mark.parametrize("ps", [{}, {"maks": 1.5, "stupen": {"ot": 3.0, "mnozhitel": 2.0}}, {"maks": 1.0}, {"maks": 0.5}, {"stupen": {"ot": 0.0, "mnozhitel": 2.0}},
                                {"stupen": {"ot": 3.0, "mnozhitel": 1.0}}, {"stupen": {"ot": 3.0}}, {"maks": 3.5}, {"stupen": {"ot": 3.0, "mnozhitel": 3.5}}])
def test_oshibki_zagruzki_znachenij_i_granica_17(ps):
    """`maks_signalov` 5: mnozhitel · (maks | q) · 5 ≤ 17 → верх 3,4; пустой, оба, ≤ 1, ot ≤ 0, нет mnozhitel — ошибка."""
    with pytest.raises(variant.VariantOshibka):
        T.pravila(pr_kw={"ves": {"po_sile": ps}})


@pytest.mark.parametrize("ves,ok", [({"po_sile": {"maks": 3.4}}, True), ({"po_sile": {"maks": 3.41}}, False), ({"mnozhitel": 2.0, "po_sile": {"maks": 1.7}}, True), ({"mnozhitel": 2.0, "po_sile": {"maks": 1.71}}, False),
                                    ({"mnozhitel": 1.0, "po_sile": {"maks": 2.0}}, True), ({"mnozhitel": 0.5, "po_sile": {"maks": 2.0}}, False), ({"mnozhitel": 1.0}, False),
                                    ({"po_sile": {"stupen": {"ot": 3.0, "mnozhitel": 3.4}}}, True), ({"po_sile": {"stupen": {"ot": 3.0, "mnozhitel": 3.41}}}, False)])
def test_uslovie_zagruzki_mnozhitel_na_maks_na_maks_signalov_ne_bolshe_17(ves, ok):
    if ok:
        assert T.pravila(pr_kw={"ves": ves}).ves.po_sile is not None
    else:
        with pytest.raises(variant.VariantOshibka):
            T.pravila(pr_kw={"ves": ves})


def test_oshibki_zagruzki_sovmestimost():
    with pytest.raises(variant.VariantOshibka, match="maks_signalov"):
        T.pravila(pr_kw=MAKS(1.5), maks_signalov=None)
    with pytest.raises(variant.VariantOshibka, match="vtoroj_den"):
        T.pravila(pr_kw=MAKS(1.5), vtoroj_den="dobavit")
    with pytest.raises(variant.VariantOshibka, match="razryv_otkr"):
        variant.iz_slovarya({"id": "x", "S1": {"ves": {"po_sile": {"maks": 1.5}}, "maks_pozicij": 2}, "S2": {}})
    assert T.pravila(pr_kw=MAKS(1.5), porog_storon={"dlinnye": 2.5, "korotkie": 2.0}, zapret_korotkih=True, ili={"sila": "polosa_doh", "okno": 5, "porog": 1.0}).ves is not None
