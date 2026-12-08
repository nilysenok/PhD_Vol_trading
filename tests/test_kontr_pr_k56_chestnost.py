"""K56, честность: вес и решение дня D известны на момент входа — порча баров дня D после решения (при «закрытии t» — с бара 1, при «следующем баре» — с бара 2: открытие бара 1 — цена входа) и всех будущих дней
не меняет ни сделки (бар входа, сторона), ни вес сделок дня D и прошлых дней (`ves.na_den`, `ves.posle`) и ни сделку и комиссию частей (`cel2`); контроль: порча прошлого дня меняет вес `ves.posle`."""
import pytest

import kontr_pr_k49 as T49
import kontr_pr_k50 as T50
import kontr_pr_k56 as H
import test_kontr_pr_k56_cel2 as TC
import test_kontr_pr_k56_na_den as TN
from moex_volatility.kontr.pravila import razryv_otkr
import kontr_pr_k28 as K

SEEDS = [11, 12, 13, 14, 15]


def porcha(dni, k, bar, seed):
    """Копия dni (17 бумаг): день k — бары с номера bar, все следующие дни — все бары случайные."""
    return {t: T50.isportit(dd, k, bar, seed + j) for j, (t, dd) in enumerate(dni.items())}


def snimok(x, e, do_dnya):
    """{тикер: [(бар входа, сторона, комиссия сделки)]} по сделкам дней ≤ do_dnya (после веса: комиссия = вес · 2 · комиссия)."""
    return {t: [(int(r[0]), float(r[1]), round(float(r[3]), 12)) for r in H.stroki(x, e, t) if int(r[0]) // H.NB - H.D0 <= do_dnya] for t in H.BUMAGI}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("den", [0, 2, 4])
def test_chestnost_na_den_porcha_posle_resheniya_ne_menyaet_ves(den, e, seed):
    dni = H.seriya(TN.plan_n("W"))
    p = H.p_ves(TN.NA)
    chisto = snimok(H.baru(dni, p), e, den)
    isporcheno = snimok(H.baru(porcha(dni, H.D0 + den, 1 + e, seed), p), e, den)
    assert chisto == isporcheno and sum(len(v) for v in chisto.values()) == sum(range(1, den + 2))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("den", [1, 3, 5])
def test_chestnost_posle_porcha_dnya_D_posle_resheniya_i_buduschih_dnej_ne_menyaet_ves(den, e, seed):
    plan = ["L", "L", "W", "L", "W", "W", "L"]
    dni = H.seriya({"AFLT": plan})
    p = H.p_ves({"mnozhitel": 1.0, "posle": {"ishod": "ubytok", "dnej": 1, "koef": 0.5}}, maks_signalov=5)
    chisto = snimok(H.baru(dni, p), e, den)
    isporcheno = snimok(H.baru(porcha(dni, H.D0 + den, 1 + e, seed), p), e, den)
    assert chisto == isporcheno and len(chisto["AFLT"]) == den + 1


def test_chestnost_posle_kontrol_porcha_proshlogo_dnya_menyaet_ves():
    plan = ["L", "L", "L"]
    dni = H.seriya({"AFLT": plan})
    p = H.p_ves({"mnozhitel": 1.0, "posle": {"ishod": "ubytok", "dnej": 1, "koef": 0.5}}, maks_signalov=5)
    chisto = H.vesa(H.baru(dni, p), 0, "AFLT")
    assert chisto == [1.0, 0.5, 0.5]
    raznye = 0
    for seed in SEEDS:
        x = H.baru(porcha(dni, H.D0, 0, seed), p)                                    # день 0 испорчен целиком: сигнала у него нет либо исход иной
        raznye += H.vesa(x, 0, "AFLT")[:2] != [1.0, 0.5]
    assert raznye >= 1


def test_chestnost_na_den_kontrol_signal_togo_zhe_dnya_menyaet_ves():
    """Контроль: убрать сигнал одной бумаги дня 1 (до решения) — n = 1 вместо 2, вес ALRS (B = 5, c = 3) — 3 вместо 2,5."""
    plan = TN.plan_n("W")
    a = H.baru(H.seriya(plan), H.p_ves(TN.NA))
    b = H.baru(H.seriya({**plan, "AFLT": [plan["AFLT"][0], None] + plan["AFLT"][2:]}), H.p_ves(TN.NA))
    assert H.vesa(a, 0, "ALRS")[0] == pytest.approx(2.5) and H.vesa(b, 0, "ALRS")[0] == pytest.approx(3.0)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("imya", sorted(TC.SC))
def test_chestnost_cel2_vhod_i_komissiya_chastej_ne_zavisyat_ot_budushchego(imya, e, seed):
    dd = TC.dd(TC.SC[imya][0])
    p = TC.p_(0.5, 1.0)
    ist = lambda d: T49.ist(d)
    a = K.baru(ist(dd), p, razryv_otkr, es=(e,))
    b = K.baru(ist(T50.isportit(dd, 6, 1 + e, seed)), p, razryv_otkr, es=(e,))
    sa, sb = a[3][e]["AFLT"][0], b[3][e]["AFLT"][0]
    assert len(sa) == len(sb) == 1 and sa[0, :2].tolist() == sb[0, :2].tolist()
    assert sa[0, 3] == pytest.approx(sb[0, 3], rel=1e-12) and a[2][e]["AFLT"].sum() == pytest.approx(b[2][e]["AFLT"].sum(), rel=1e-12) == pytest.approx(2 * K.COMM)


def test_chestnost_kontrol_ishodnyj_ryad_ne_ravnyj_isporchennomu():
    dd = TC.dd(TC.SC["U1_i_U2_v_raznyh_barah"][0])
    assert T50.isportit(dd, 6, 1, 11) != dd and T50.isportit(dd, 6, 1, 11)[:6] == dd[:6]
