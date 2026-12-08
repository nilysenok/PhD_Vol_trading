"""K57: `razryv_otkr.otbor_po_itogu` {min_sdelok m} и `razryv_otkr.pauza_bumagi` k. Известные ответы — независимыми перебором (`kontr_pr_k57.itog_ruchnoj`, `pauza_ruchnaya`): `L` — убыток −2 · комиссия, `W` — прибыль (цель на баре 1),
теневой итог ведётся по всем сигналам, прошедшим прочие отборы (и по пропущенным); день D в итог не входит; нулевой итог — сделки нет; пауза — по состоявшимся сделкам и торговым дням бумаги."""
import pytest

import kontr_pr_k28 as K
import kontr_pr_k49 as T49
import kontr_pr_k51 as T
import kontr_pr_k56 as H56
import kontr_pr_k57 as H
from moex_volatility.kontr.pravila import razryv_otkr

L, W = "L", "W"
RES = {L: -2 * K.COMM, W: 1.0}                    # W — «много больше комиссии» (проверяется ниже по настоящему результату)
B = H.BUMAGI


def p_(m, **kw):
    return T.pravila(maks_signalov=5, otbor_po_itogu={"min_sdelok": m}, **kw)


def pz(k, **kw):
    return T.pravila(maks_signalov=5, pauza_bumagi=k, **kw)


def dni(x, e, t="AFLT"):
    return H56.dni_sdelok(x, e, t)


def ruchnoj(plan, m):
    return H.itog_ruchnoj([RES[s] if s else None for s in plan], m)


def test_w_znachitelno_bolshe_komissii():
    x = H56.baru(H56.seriya({"AFLT": [W, L]}), T.pravila(maks_signalov=5))
    r = H56.stroki(x, 0, "AFLT")
    assert r[0, 2] - r[0, 3] > 8 * 2 * K.COMM and r[1, 2] - r[1, 3] == pytest.approx(-2 * K.COMM)


TABLICA = [      # (план AFLT, m)
    ([L, L, W, W, L], 2), ([L, L, W, W, L], 3), ([L, L, L, L, L, L, W, L], 2), ([L, L, L, L, L, L, W, L], 5), ([W, L, L, L, W, L], 1),
    ([L, None, None, L, W, L, L], 2), ([W, W, W, W], 2), ([L, L, L, L], 1), ([L, W, L, W, L, L, L], 2),
]


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("plan,m", TABLICA)
def test_otbor_po_itogu_izvestnye_otvety(plan, m, e):
    ozh = ruchnoj(plan, m)
    x = H56.baru(H56.seriya({"AFLT": plan}), p_(m))
    assert dni(x, e) == ozh


def test_otbor_iz_zadachi_vosstanovlenie_cherez_pushchennyj_den():
    """[L, L, L, L, L, L, W, L], m = 2: дни 2…6 пропущены (теневой итог < 0), в день 7 теневой итог положителен (день 6 — пропущенная `W`, она в итог входит): сделка есть."""
    assert ruchnoj([L, L, L, L, L, L, W, L], 2) == [0, 1, 7]
    x = H56.baru(H56.seriya({"AFLT": [L, L, L, L, L, L, W, L]}), p_(2))
    assert dni(x, 0) == [0, 1, 7] and dni(x, 1) == [0, 1, 7]


def test_nulevoj_itog_sdelki_net():
    """Комиссия 0: `L` — результат ровно 0; при m = 2 в день 2 итог = 0 — сделки нет, и в день 3 тоже (итог все ещё 0, `W` дня 3 пропущена)."""
    x = H56.baru(H56.seriya({"AFLT": [L, L, L, W]}), p_(2), comm=0.0)
    assert dni(x, 0) == [0, 1] and dni(x, 1) == [0, 1]


def test_itog_ne_vklyuchaet_den_D():
    """В день 0 (n = 0 < m) сделка есть при любом m; при m = 1 день 1 открыт только если итог дня 0 положителен (`W`), не открыт после `L`; результат дня D в свой итог не входит."""
    assert dni(H56.baru(H56.seriya({"AFLT": [W, W]}), p_(1)), 0) == [0, 1]
    assert dni(H56.baru(H56.seriya({"AFLT": [L, W]}), p_(1)), 0) == [0]


@pytest.mark.parametrize("e", [0, 1])
def test_bumagi_nezavisimy(e):
    x = H56.baru(H56.seriya({"AFLT": [L, L, L], "ALRS": [W, W, W], "HYDR": [L, W, W]}), p_(1))
    assert dni(x, e, "AFLT") == [0] and dni(x, e, "ALRS") == [0, 1, 2]
    assert dni(x, e, "HYDR") == ruchnoj([L, W, W], 1) == [0, 2]                  # пропущенный день 1 (`W`) — теневая сделка: итог дня 2 положителен


def test_teni_vedutsya_po_propushchennym_bumagam_i_posle_zapasa_do_celi():
    """Сигнал дня 2 с запасом ниже порога `zapas_do_celi` — не сделка и не теневая сделка: при m = 3 сделка дня 3 открыта (теневых сделок до неё 2 < 3), а не пропущена (было бы 3 при m = 3 и итоге < 0)."""
    o3, o16 = T49.otkr(3.0), T49.otkr(1.6)
    porog = ((101.0 - o3) / 2 / o3 * 100.0 + (101.0 - o16) / 2 / o16 * 100.0) / 2
    plan = [(L, 3.0), (L, 3.0), (L, 1.6), (W, 3.0)]
    x = H56.baru(H56.seriya({"AFLT": plan}), p_(3, zapas_do_celi=porog))
    assert dni(x, 0) == [0, 1, 3]
    x = H56.baru(H56.seriya({"AFLT": plan}), p_(2, zapas_do_celi=porog))
    assert dni(x, 0) == [0, 1]
    x = H56.baru(H56.seriya({"AFLT": plan}), p_(3))                                                   # без `zapas_do_celi` день 2 — теневая сделка: итог < 0, n = 3 — день 3 пропущен
    assert dni(x, 0) == [0, 1, 2]


@pytest.mark.parametrize("e", [0, 1])
def test_schet_s_nachala_dannyh_proshlye_dni_do_perioda_vhodyat(e):
    """Период показателей начинается с дня 2, но теневой итог — с начала данных: [L, L, L, W], m = 2: день 2 пропущен (итог дней 0, 1 < 0), день 3 пропущен — строк сделок в периоде нет."""
    ist = T.istochnik(H56.seriya({"AFLT": [L, L, L, W]}))
    a = (H56.D0 + 2) * H56.NB
    x = razryv_otkr.baru(ist, "S1", p_(2), (e,), B, K.COMM, 0, False, "osnovnaya", {t: (a, 10 ** 6) for t in B})
    assert len(x[3][e]["AFLT"][0]) == 0
    x = razryv_otkr.baru(ist, "S1", T.pravila(maks_signalov=5), (e,), B, K.COMM, 0, False, "osnovnaya", {t: (a, 10 ** 6) for t in B})
    assert len(x[3][e]["AFLT"][0]) == 2                                                                  # контроль: без поля в периоде две сделки


# ---- pauza_bumagi ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_pauza_izvestnye_otvety(k, e):
    plan = [L] * 8
    ozh = H.pauza_ruchnaya([True] * 8, k)
    assert ozh == list(range(0, 8, k + 1))
    assert dni(H56.baru(H56.seriya({"AFLT": plan}), pz(k)), e) == ozh


@pytest.mark.parametrize("e", [0, 1])
def test_pauza_so_sdelkami_i_propuskami(e):
    plan = [L, None, L, L, None, None, W, L, L]
    ozh = H.pauza_ruchnaya([s is not None for s in plan], 2)
    assert ozh == [0, 3, 6]                       # перебор: день 0 — сделка; день 2 в паузе (0 — два дня назад); день 3 — окно 1…2 свободно; день 6 — окно 4…5 свободно; дни 7, 8 в паузе
    assert dni(H56.baru(H56.seriya({"AFLT": plan}), pz(2)), e) == ozh


def test_pauza_schitaet_sostoyavshiesya_sdelki_a_ne_signaly():
    """Сигнал дня 0 отсечён `zapas_do_celi` (сделки нет) — пауза не начинается: сделка дня 1 есть (при k = 2); сигнал, пропущенный самой паузой, пауз не продлевает: [0, 3]."""
    o3, o16 = T49.otkr(3.0), T49.otkr(1.6)
    porog = ((101.0 - o3) / 2 / o3 * 100.0 + (101.0 - o16) / 2 / o16 * 100.0) / 2
    x = H56.baru(H56.seriya({"AFLT": [(L, 1.6), (L, 3.0), (L, 3.0), (L, 3.0), (L, 3.0)]}), pz(2, zapas_do_celi=porog))
    assert dni(x, 0) == [1, 4]
    x = H56.baru(H56.seriya({"AFLT": [(L, 3.0)] * 7}), pz(2))
    assert dni(x, 0) == [0, 3, 6]


def test_pauza_po_bumage_nezavisima_i_den_bez_signala_idet_v_schet():
    x = H56.baru(H56.seriya({"AFLT": [L, L, L, L], "ALRS": [None, L, L, L]}), pz(1))
    assert dni(x, 0, "AFLT") == [0, 2] and dni(x, 0, "ALRS") == [1, 3]


def test_pauza_po_torgovym_dnyam_a_ne_kalendarnym():
    """День 0 плана — пятница, день 1 — понедельник (календарная разница 3): при k = 2 понедельник — следующий торговый день после пятницы, пауза его закрывает."""
    import pandas as pd
    dd = K.daty(H56.D0 + 2)
    assert dd[H56.D0].dayofweek == 4 and dd[H56.D0 + 1].dayofweek == 0 and (dd[H56.D0 + 1] - dd[H56.D0]) == pd.Timedelta(days=3)
    assert dni(H56.baru(H56.seriya({"AFLT": [L, L]}), pz(2)), 0) == [0]
