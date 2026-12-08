"""K59, `ves.tormoz`: вес дня D = q, если П(D−1) ≥ prosadka (независимый ответ — цикл по дням); граница «≥»; день D в П не входит; ряд ведётся по фактическим весам (последовательность);
ряд равен ряду показателя «Просадка» (`metriki.metriki_bumagi`); при счёте периода ряд начинается с начала периода; вместе с `ves.posle` и `ves.mnozhitel`."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_k51 as T
import kontr_pr_k56 as H56
import kontr_pr_k59 as H
from moex_volatility.kontr import metriki
from moex_volatility.kontr.pravila import pokazateli, pokazateli_schet as ps, ves_tormoz as vtz

PLAN = ["L", "L", "W", "L", "L", "L", "W", "L", "L", "W", "L", "L"]
BAZA = dict(maks_signalov=5)
PER = ps.Period(pd.Timestamp("2015-01-01"), pd.Timestamp("2016-12-31"))


def p_t(d, q, mn=1.0, **kw):
    return H56.p_ves(H.ves_t(d, q, mn, **kw), **BAZA)


def nets_bazy(dni, e):
    return H.nety(H.baru(dni, T.pravila(**BAZA)), e, "AFLT")


def obshchij(dni, p, nach=None):
    """Общий счёт (`pokazateli_schet.barnye_ryady`): с `ves.mnozhitel`; период начинается в `nach` (по умолчанию — с начала данных)."""
    return ps.barnye_ryady(T.istochnik(dni), "S1", p, (0, 1), PER, H.BUMAGI, H.COMM, False, 0, nach or PER.nachalo)


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("d,q", [(0.2, 0.25), (0.15, 0.5), (0.1, 0.5), (0.2, 2.0), (5.0, 0.5)])
def test_ves_dnya_raven_nezavisimomu_otvetu(e, d, q):
    dni = H56.seriya(H.plan_n(PLAN))
    ozh, _ = H.ozhidaemye(nets_bazy(dni, e), d, q)
    x = H.baru(dni, p_t(d, q))
    assert H.vesa(x, e, "AFLT") == ozh
    assert len(H56.stroki(x, e, "AFLT")) == len(PLAN)                                  # тормоз сделок не отбирает
    assert (len(set(ozh)) > 1) == (d != 5.0)                                              # контроль: при пороге выше любой просадки тормоза нет, иначе веса меняются


@pytest.mark.parametrize("e", [0, 1])
def test_vesa_vseh_torguyushchih_bumag_dnya_odinakovy(e):
    x = H.baru(H56.seriya(H.plan_n(PLAN)), p_t(0.2, 0.25))
    assert all(H.vesa(x, e, t) == H.vesa(x, e, "AFLT") for t in H.BUMAGI[:5])
    assert all(len(H56.stroki(x, e, t)) == 0 for t in H.BUMAGI[5:])


@pytest.mark.parametrize("e", [0, 1])
def test_granitsa_poroga_vklyuchena(e):
    """17 бумаг, убыток дня 0 — ровно 2⁻⁸ на бумагу: П(день 0) = 0,390625 % точно. d = П — тормоз со дня 1; d чуть больше — ещё нет."""
    dni = H56.seriya({t: ["L"] * 5 for t in H.BUMAGI})
    p = lambda d: H56.p_ves(H.ves_t(d, 0.5), maks_signalov=17)
    assert H.vesa(H.baru(dni, p(0.390625)), e, "AFLT") == [1.0, 0.5, 0.5, 0.5, 0.5]
    assert H.vesa(H.baru(dni, p(0.3906251)), e, "AFLT")[:2] == [1.0, 1.0]


@pytest.mark.parametrize("e", [0, 1])
def test_pervyj_den_bez_tormoza_pri_lyubom_poroge(e):
    """П(D−1) на первом дне сделок = 0: тормоз не действует, как бы мал ни был порог."""
    x = H.baru(H56.seriya(H.plan_n(["L", "L"])), p_t(1e-9, 0.5))
    assert H.vesa(x, e, "AFLT") == [1.0, 0.5]


@pytest.mark.parametrize("e", [0, 1])
def test_tormoz_s_posle_veca_peremnozhayutsya(e):
    """`posle` (убыток 1 день → 0,5) и тормоз (d = 0,1 → 0,25) вместе: вес дня = posle × tormoz; исход дня для `posle` — на единицу веса (тормоз в исход не входит); ряд тормоза — по итоговым весам."""
    dni = H56.seriya(H.plan_n(["L", "L", "L", "W", "L", "L"]))
    posle = {"ishod": "ubytok", "dnej": 1, "koef": 0.5}
    nets = nets_bazy(dni, e)
    baza = H56.vesa_ruchnye_posle(nets, "ubytok", 1, 0.5)
    ozh, _ = H.ozhidaemye(nets, 0.1, 0.25, baza=baza)
    x = H.baru(dni, H56.p_ves(H.ves_t(0.1, 0.25, posle=posle), **BAZA))
    assert H.vesa(x, e, "AFLT") == ozh and ozh[1] == ozh[3] == 0.125              # дни 1 и 3: после убытка (posle 0,5) и при просадке выше порога (0,25)
    assert ozh != H.ozhidaemye(nets, 0.1, 0.25)[0] and ozh != baza


def test_ryad_ravenn_ryadu_pokazatelya_prosadka(monkeypatch):
    """Внутренний ряд тормоза (бумаги × дни, с `mnozhitel`) совпадает с дневным рядом, по которому считается «Просадка»: наибольшая просадка каждой бумаги × 100 равна `prosadka_pct` показателя."""
    plan = {"AFLT": ["L", "L", "W", "L", "L", "W"], "ALRS": ["L", "W", "L", "L", "W", "L"], "HYDR": ["W", "L", "L", "W", "L", "L"]}
    dni, zapisi, orig = H56.seriya(plan), [], vtz.schet
    monkeypatch.setattr(vtz, "schet", lambda *a: zapisi.append(orig(*a)) or zapisi[-1])
    x = obshchij(dni, p_t(0.05, 0.5, mn=2.0))
    ist = T.istochnik(dni)
    assert len(zapisi) == 2
    for e, (ves, net, start) in enumerate(zapisi):
        assert 0.5 in ves.values() and 1.0 in ves.values()                                # контроль: тормоз сработал не везде
        for j, t in enumerate(H.BUMAGI):
            vh = ist.ryad("10m", "osnovnaya", t, False, "osnovnaya")
            r = pokazateli.dnevnoj(vh.t, x[0][e][t], x[1][e][t], x[2][e][t], 0, vh.n)
            pok = metriki.metriki_bumagi(r["q"], r["net"])["prosadka_pct"]
            moj = 100.0 * float(np.max(vtz.tekushchaya(net[j, start[j]:])))
            assert moj == pytest.approx(pok, abs=1e-12, rel=1e-12), (e, t)
            assert float(net[j].sum()) == pytest.approx(float(r["net"].sum()), abs=1e-12)
        assert max(100.0 * float(np.max(vtz.tekushchaya(net[j, start[j]:]))) for j in range(17)) > 0


def test_tekushchaya_ravna_formule_pokazatelya_na_sluchajnyh_ryadah():
    rng = np.random.default_rng(59)
    for _ in range(30):
        net = rng.normal(0, 0.01, int(rng.integers(1, 200)))
        assert 100.0 * float(np.max(vtz.tekushchaya(net))) == metriki.metriki_bumagi(np.ones(len(net)), net)["prosadka_pct"]
    assert len(vtz.tekushchaya([])) == 0 and float(vtz.tekushchaya([-1.0])[0]) == 0.0      # пик берётся по значениям ряда (как у показателя): первый день — нулевая просадка


def vesa_perioda(dni, p, nach, e):
    x = obshchij(dni, p, nach)
    return [round(float(r[3]) / (2 * H.COMM * p.ves.mnozhitel), 9) for r in x[3][e]["AFLT"][0]]


@pytest.mark.parametrize("e", [0, 1])
def test_ryad_nachinaetsya_s_nachala_perioda(e):
    """Период начинается в день без сделок (индекс 2): убытки дней 0 и 1 в ряд не входят, первая сделка периода — вес 1 (П = 0); при счёте с начала данных она тормозится."""
    plan = ["L", "L", None, "L", "L", "W", "L", "L", "W", "L"]
    dni = H56.seriya(H.plan_n(plan))
    nach = K.daty(len(dni["AFLT"]))[H.D0 + 2]
    p = p_t(0.15, 0.5)
    nets = nets_bazy(dni, e)
    ozh_period, _ = H.ozhidaemye(nets[2:], 0.15, 0.5)
    ozh_vse, _ = H.ozhidaemye(nets, 0.15, 0.5)
    assert vesa_perioda(dni, p, nach, e) == ozh_period
    assert vesa_perioda(dni, p, None, e) == ozh_vse[:len(ozh_vse)] and ozh_vse[2:] != ozh_period       # контроль: ряд с начала данных дал бы другие веса
    assert ozh_period[0] == 1.0 and ozh_vse[2] == 0.5


def test_pustoj_ryad_ne_ronyaet():
    """Нет сделок — тормоз ничего не делает."""
    x = H.baru(H56.seriya({"AFLT": [None, None]}), p_t(0.1, 0.5))
    assert all(len(H56.stroki(x, e, t)) == 0 for e in (0, 1) for t in H.BUMAGI)
