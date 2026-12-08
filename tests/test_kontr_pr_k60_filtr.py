"""K60, `razryv_otkr.filtr_korotkih`: короткая сделка — только если C(D−1) строго ниже (`nizhe`) либо строго выше (`vyshe`) средней закрытий D−okno … D−1 (бумага — `trend`, индекс — `rynok`);
длинные не затрагиваются; день D в среднюю не входит; тот же код, что `filtr_dlinnyh` (`storony.filtr`); вместе с `filtr_dlinnyh` допустим."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k60 as H
from moex_volatility.kontr.pravila import filtr_korotkih as fk, storony as st, vnutridnevnye as vn

HIST = [100.0 if i % 2 == 0 else 101.0 for i in range(24)]
VYSHE = HIST                                                                   # C(D−1) = 101 > среднее 5 закрытий 100,6
NIZHE = HIST[:19] + [100.0, 102.0, 101.0, 100.0, 99.0]                          # C(D−1) = 99 < среднее 100,4
RAVNO = HIST[:19] + [99.0, 101.0, 98.0, 102.0, 100.0]                           # C(D−1) = 100 = среднее 100 (точно)
OKNO = 5


def p(vid="trend", znak="nizhe", **kw):
    return H.pravila(filtr_korotkih={"vid": vid, "okno": OKNO, "znak": znak}, **kw)


def kr(zakr):
    return H.dni_zakr(zakr, storona=1)                                          # короткий сигнал в день D


def dl(zakr):
    return H.dni_zakr(zakr, storona=-1)                                         # длинный сигнал в день D


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("zakr,nizhe_ok,vyshe_ok", [(VYSHE, False, True), (NIZHE, True, False), (RAVNO, False, False)])
def test_trend_korotkaya_po_znaku_strogo(e, zakr, nizhe_ok, vyshe_ok):
    assert (H.storona(kr(zakr), p(znak="nizhe"), e) == -1.0) is nizhe_ok
    assert (H.storona(kr(zakr), p(znak="vyshe"), e) == -1.0) is vyshe_ok
    assert H.storona(kr(zakr), H.pravila(), e) == -1.0                          # контроль: без поля короткая есть


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("zakr", [VYSHE, NIZHE, RAVNO])
@pytest.mark.parametrize("znak", ["nizhe", "vyshe"])
def test_dlinnye_ne_zatragivayutsya(e, zakr, znak):
    assert H.storona(dl(zakr), p(znak=znak), e) == 1.0


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("zakr", [VYSHE, NIZHE])
def test_den_D_v_srednyuyu_ne_vhodit(e, zakr):
    """Закрытие и открытие дня D (вплоть до +−порядков) не меняют решение: C(D−1) сравнивается со средней дней до D."""
    for znak in ("nizhe", "vyshe"):
        r = {H.storona(H.dni_zakr(zakr, storona=1, c_d=c), p(znak=znak), e) for c in (None, 1.0, 1e6)}
        assert len(r) == 1


def ind_vyshe(n=25):
    return [1000.0 + 10.0 * i for i in range(n)]


@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("ind,nizhe_ok", [(ind_vyshe(), False), (ind_vyshe()[::-1], True)])
def test_rynok_korotkaya_po_indeksu(e, ind, nizhe_ok):
    dni = kr(HIST)
    assert (H.storona(dni, p("rynok", "nizhe"), e, ind=ind) == -1.0) is nizhe_ok
    assert (H.storona(dni, p("rynok", "vyshe"), e, ind=ind) == -1.0) is (not nizhe_ok)
    assert H.storona(dl(HIST), p("rynok", "nizhe"), e, ind=ind) == 1.0 and H.storona(dl(HIST), p("rynok", "vyshe"), e, ind=ind) == 1.0     # длинные — без фильтра
    ind2 = ind[:-1] + [5000.0]                                                   # индекс дня D решения не меняет
    assert H.storona(dni, p("rynok", "nizhe"), e, ind=ind2) == H.storona(dni, p("rynok", "nizhe"), e, ind=ind)


@pytest.mark.parametrize("e", [0, 1])
def test_vmeste_s_filtr_dlinnyh_oba_nezavisimy(e):
    """Бумага выше средней: покупка проходит `filtr_dlinnyh` (trend), продажа блокируется `nizhe`; ниже средней — наоборот."""
    fd = {"vid": "trend", "okno": OKNO}
    pp = p(filtr_dlinnyh=fd)
    assert H.storona(dl(VYSHE), pp, e) == 1.0 and H.storona(kr(VYSHE), pp, e) is None
    assert H.storona(dl(NIZHE), pp, e) is None and H.storona(kr(NIZHE), pp, e) == -1.0
    assert H.storona(dl(RAVNO), pp, e) is None and H.storona(kr(RAVNO), pp, e) is None


@pytest.mark.parametrize("vid", ["trend", "rynok"])
def test_nizhe_dopolnyaet_vyshe_tam_gde_okno_opredeleno(vid):
    """Случайный ряд без равенств: «ниже» — ровно дополнение «выше» на барах, где окно определено; до окна обе ложны."""
    rng = np.random.default_rng(8)
    zakr = list(100.0 + np.cumsum(rng.normal(0, 1, 40)))
    ist = K.istochnik([K.pl(c) for c in zakr], ind=K.indeks_df(40, close=list(1000.0 + np.cumsum(rng.normal(0, 5, 40)))))
    vh = ist.ryad("10m", "osnovnaya", "AFLT", False, "osnovnaya")
    f = fk.FiltrKorotkih(vid, 10, "nizhe")
    pr = p(vid)
    a, b = st.filtr(ist, vh, pr, "osnovnaya", f), st.filtr(ist, vh, pr, "osnovnaya", f, nizhe=True)
    opredeleno = np.arange(vh.n) >= 10 * K.NB                                    # первые 10 дней без окна
    assert not a[~opredeleno].any() and not b[~opredeleno].any()
    assert np.array_equal(a[opredeleno], ~b[opredeleno]) and a[opredeleno].any() and b[opredeleno].any()


def test_filtr_dlinnyh_i_korotkih_odna_funkciya(monkeypatch):
    """Оба поля идут через `storony.filtr` (общая функция, не копия): вызовы с `f` = None / полем `filtr_korotkih`; `filtr_korotkih` ссылается на тот же модуль."""
    assert fk.st is st and vn.storony is st
    vyzovy = []
    nast = st.filtr
    monkeypatch.setattr(st, "filtr", lambda *a, **kw: vyzovy.append((a[4:], kw)) or nast(*a, **kw))
    H.sd(kr(VYSHE), H.pravila(filtr_dlinnyh={"vid": "trend", "okno": OKNO}))
    assert vyzovy == [((), {})]
    vyzovy.clear()
    H.sd(kr(VYSHE), p(znak="nizhe"))
    assert len(vyzovy) == 1 and vyzovy[0][0] == (p().razryv_otkr.filtr_korotkih,) and vyzovy[0][1] == {"nizhe": True}
