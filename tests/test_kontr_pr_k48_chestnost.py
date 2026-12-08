"""K48, честность: порча баров после момента решения (со второго бара дня D) и будущих дней не меняет отбор — бар и цену входа — ни у `zapret_korotkih`, ни у `porog_storon`, `filtr_dlinnyh` (`trend`, `rynok`),
`diapazon`, при обоих исполнениях; контроли — изменение того, от чего отбор зависит (дата, порог стороны, история, диапазон, индекс), результат меняет."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k47 as T7
import kontr_pr_k48 as T
import test_kontr_pr_k48_diapazon as TD
import test_kontr_pr_k48_storony as TS
from moex_volatility.kontr.pravila import vnutridnevnye as vn

PORCHA_S = 2                                                       # бары дня D с номера 2 (при «следующем баре» вход — бар 1)
KR_VNE, KR_V = "2022-06-01", "2022-03-01"


def ist_iz(dni, ind=None, X=None):
    return T.ist_dat(dni, X) if X else K.istochnik(dni, ind=None if ind is None else K.indeks_df(len(dni), close=ind))


def vhod(sc, e=0, dni=None, ind="-", p=None, X="-", budushchie=None):
    """Входы дня D сценария sc = (дни, правила, индекс, дата): [(бар входа − начало дня D, цена входа, сторона)]. Подмены: dni, ind, p, X; budushchie — дни после D."""
    d, pr, ix, x = sc
    d, pr = d if dni is None else dni, pr if p is None else p
    ix, x = ix if ind == "-" else ind, x if X == "-" else X
    D0 = 12 * (len(d) - 1)
    if budushchie:
        d = d + budushchie
        ix = None if ix is None else list(ix) + [1000.0] * (len(d) - len(ix))
    return [(x_[0] - D0, round(float(x_[1]), 9), x_[4]) for x_ in T.sdelki(ist_iz(d, ix, x), pr, e, vn_mod=vn) if D0 <= x_[0] < D0 + 12]


def isporchen(den, rng):
    c = den[0][0]
    return [b if i < PORCHA_S else T.sluchajnyj_bar(rng, c) for i, b in enumerate(den)]


def sc(dni, p, ind=None, X=None):
    return dni, p, ind, X


PS = lambda a, b: T.S1(porog_storon={"dlinnye": a, "korotkie": b})
# имя: (сценарий, ожидаемое число входов дня D)
STSENARII = {
    "zapret_dlinnaya": (sc(T.dni_zakr(K.ISTORIYA, T7.dl()), T.S1(zapret_korotkih=True), X=KR_V), 1),
    "zapret_korotkaya_vne_perioda": (sc(T.dni_zakr(K.ISTORIYA, T7.kr()), T.S1(zapret_korotkih=True), X=KR_VNE), 1),
    "zapret_korotkaya_v_period": (sc(T.dni_zakr(K.ISTORIYA, T7.kr()), T.S1(zapret_korotkih=True), X=KR_V), 0),
    "porog_storon_korotkaya": (sc(T.dni_zakr(K.ISTORIYA, T.den(TS.VVERH)), PS(TS.Z + 0.1, TS.Z - 0.1)), 1),
    "porog_storon_dlinnaya": (sc(T.dni_zakr(K.ISTORIYA, T.den(TS.VNIZ)), PS(TS.Z - 0.1, TS.Z + 0.1)), 1),
    "trend": (sc(T.dni_zakr(TS.H_VYSHE, T7.dl()), T.S1(filtr_dlinnyh={"vid": "trend", "okno": 5})), 1),
    "rynok": (sc(T.dni_zakr(K.ISTORIYA, T7.dl()), T.S1(filtr_dlinnyh={"vid": "rynok", "okno": 5}), TS.IND_VYSHE), 1),
    "diapazon_prodazha": (sc(TD.istoriya() + [T.den(104.0)], T.diap(porog=1.0)), 1),
    "diapazon_pokupka": (sc(TD.istoriya() + [T.den(97.0)], T.diap(porog=0.0)), 1),
}


@pytest.mark.parametrize("zerno", range(5))
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("imya", sorted(STSENARII))
def test_porcha_posle_momenta_resheniya_i_budushchih_dnej_otbor_ne_menyaet(imya, e, zerno):
    s, n = STSENARII[imya]
    osn = vhod(s, e)
    assert len(osn) == n
    rng = np.random.default_rng(zerno)
    isp = s[0][:-1] + [isporchen(s[0][-1], rng)]
    assert vhod(s, e, dni=isp) == osn                                          # порча баров дня D со второго
    if s[3] is None:                                                           # будущие дни (у сценариев с датами календарь — по числу дней)
        assert vhod(s, e, dni=isp, budushchie=T.sluchajnye_dni(rng, 3)) == osn


def test_kontrol_otbor_zavisit_ot_togo_chto_dolzhno():
    s = lambda i: STSENARII[i][0]
    assert vhod(s("zapret_korotkaya_vne_perioda")) != vhod(s("zapret_korotkaya_vne_perioda"), X=KR_V) == []                    # дата внутри периода — сделка пропала
    assert vhod(s("porog_storon_korotkaya")) != vhod(s("porog_storon_korotkaya"), p=PS(TS.Z - 0.1, TS.Z + 0.1)) == []           # пороги сторон перепутаны
    assert vhod(s("trend")) != vhod(s("trend"), dni=T.dni_zakr(TS.H_NIZHE, T7.dl())) == []
    assert vhod(s("rynok")) != vhod(s("rynok"), ind=TS.IND_NIZHE) == []
    d = TD.istoriya()
    d[-5] = TD.den_hl(d[-5][0][3], 130.0, 99.0)                                                                                # день N−5: максимум 130 — открытие 104 диапазон не пробивает
    assert vhod(s("diapazon_prodazha")) != vhod(s("diapazon_prodazha"), dni=d + [T.den(104.0)]) == []
    assert vhod(s("diapazon_pokupka")) != vhod(s("diapazon_pokupka"), dni=TD.istoriya() + [T.den(97.0, 96.0)])                 # первый бар дня — другая цена входа
    assert vhod(s("trend")) != vhod(s("trend"), dni=T.dni_zakr(TS.H_VYSHE, T7.dl(b0=(96.0, 96.5, 94.5, 95.2))))


def test_budushchie_dni_i_porcha_ne_menyayut_signal_diapazona():
    rng = np.random.default_rng(7)
    base = TD.istoriya() + [T.den(104.0)]
    r = T.diap(porog=1.0).razryv_otkr

    def sig(dni):
        vh = K.istochnik(dni).ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
        return TD.razryv_otkr.signal(vh, vn.Dni(vh), r)
    a = sig(base)
    b = sig(base[:-1] + [isporchen(base[-1], rng)] + T.sluchajnye_dni(rng, 4))
    assert [list(x[:len(base)]) for x in b] == [list(x) for x in a]
