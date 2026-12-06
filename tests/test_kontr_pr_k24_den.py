"""K24, G2: день известности недельного бара — календарь торгов (дни индекса), неполная неделя, у бумаги нет бара в L(W), торговая суббота.
Мутанты: «виден в среду», «календарная пятница без учёта календаря» — каждый ловится."""
import numpy as np
import pytest

import kontr_pr_k24 as K
from moex_volatility.kontr.pravila import nedelya

# две недели: 05–09.01.2015 и 12–16.01.2015 (пн–пт)
N1 = ["2015-01-05", "2015-01-06", "2015-01-07", "2015-01-08", "2015-01-09"]
N2 = ["2015-01-12", "2015-01-13", "2015-01-14", "2015-01-15", "2015-01-16"]


def razbor(bum, ind, funk=None, hvost=True):
    """Недели, переведённые в даты: [([даты бара], дата известности)]. hvost: к календарю индекса добавлен понедельник 19.01 следующей недели — иначе последняя
    неделя ряда индекса считалась бы незакрытой (K24)."""
    b, i = K.dni(*bum), K.dni(*(list(ind) + (["2015-01-19"] if hvost else [])))
    sp = (funk or nedelya.dni_izvestnosti)(b, i)
    dat = lambda x: np.datetime64(int(x), "D").astype(str)
    return [([dat(d) for d in b[a:c]], dat(b[k])) for a, c, k, _ in sp]


def test_polnaya_nedelya_izvestna_v_pyatnitsu():
    r = razbor(N1 + N2, N1 + N2)
    assert r == [(N1, "2015-01-09"), (N2, "2015-01-16")]


def test_prazdnik_v_pyatnitsu_L_chetverg():
    """Пятницы 09.01 нет ни у индекса, ни у бумаги: L(W) — четверг 08.01, бар известен в четверг."""
    nedelya1 = N1[:4]
    r = razbor(nedelya1 + N2, nedelya1 + N2)
    assert r[0] == (nedelya1, "2015-01-08")


def test_torgovaya_subbota_L_subbota():
    """Суббота 10.01 торговая (есть у индекса и бумаги): L(W) — суббота, бар известен в субботу и включает её."""
    nedelya1 = N1 + ["2015-01-10"]
    r = razbor(nedelya1 + N2, nedelya1 + N2)
    assert r[0] == (nedelya1, "2015-01-10")


def test_u_bumagi_net_bara_v_L_izvestna_na_pervom_bare_posle():
    """Пятницы 09.01 нет у бумаги (есть у индекса): известна на первом баре бумаги после L — понедельник 12.01; в бар входят только дни недели W."""
    bum = N1[:4] + N2
    r = razbor(bum, N1 + N2)
    assert r[0] == (N1[:4], "2015-01-12")
    assert r[1] == (N2, "2015-01-16")


def test_bar_bumagi_posle_L_ne_vhodit():
    """Суббота торгуется только у бумаги (нет у индекса): L(W) — пятница, субботний бар бумаги в бар недели W не входит."""
    bum = N1 + ["2015-01-10"] + N2
    r = razbor(bum, N1 + N2)
    assert r[0] == (N1, "2015-01-09")


def test_nedelya_bez_dnej_indeksa_bara_net():
    """Неделя есть у бумаги, но календаря индекса на ней нет — недельного бара нет (молча не придумываем L(W))."""
    r = razbor(N1 + N2, N1)
    assert [x[1] for x in r] == ["2015-01-09"]


def test_poslednyaya_nedelya_ryada_indeksa_ne_zakryta():
    """Ряд обрывается посреди недели (как 30.12.2021 и 03.02.2026): частичная неделя бара не даёт; та же неделя, за которой в календаре есть следующая, — даёт."""
    assert razbor(N1 + N2[:2], N1 + N2[:2], hvost=False) == [(N1, "2015-01-09")]
    assert razbor(N1 + N2, N1 + N2, hvost=False) == [(N1, "2015-01-09")]              # даже полная неделя, если после неё в календаре ничего нет
    assert razbor(N1 + N2[:2], N1 + N2[:2]) == [(N1, "2015-01-09"), (N2[:2], "2015-01-13")]       # в календаре за неделей есть следующая: L(W) = вторник, неделя закрыта
    assert [x[1] for x in razbor(N1 + N2, N1 + N2)] == ["2015-01-09", "2015-01-16"]


def test_nezakrytaya_nedelya_v_signal_ne_vhodit():
    """У бумаги бары есть, но к L(W) данных ещё нет (бар >= L отсутствует): недельного бара нет."""
    r = razbor(N1 + N2[:3], N1 + N2)
    assert [x[1] for x in r] == ["2015-01-09"]


def test_mutant_sreda_lovitsya(monkeypatch):
    ozh = razbor(N1 + N2, N1 + N2)
    assert razbor(N1 + N2, N1 + N2, K.mutant_sreda) != ozh
    monkeypatch.setattr(nedelya, "dni_izvestnosti", K.mutant_sreda)
    with pytest.raises(AssertionError):
        test_polnaya_nedelya_izvestna_v_pyatnitsu()


@pytest.mark.parametrize("test", [test_prazdnik_v_pyatnitsu_L_chetverg, test_torgovaya_subbota_L_subbota])
def test_mutant_kalendarnaya_pyatnitsa_lovitsya(monkeypatch, test):
    monkeypatch.setattr(nedelya, "dni_izvestnosti", K.mutant_kalendarnaya_pyatnitsa)
    with pytest.raises(AssertionError):
        test()


def test_mutant_kalendarnaya_pyatnitsa_na_polnoj_nedele_ne_otlichim():
    """Контроль: на обычной неделе мутант совпадает с контрактом — различие он даёт только на календаре с праздником или субботой."""
    assert razbor(N1 + N2, N1 + N2, K.mutant_kalendarnaya_pyatnitsa) == razbor(N1 + N2, N1 + N2)


def test_den_izvestnosti_v_gotovit_sig_tolko_v_nem():
    """Сквозная проверка: сигналы `gotovit` стоят только в дни известности (`zav`), в том числе при праздниках и торговой субботе."""
    from moex_volatility.kontr.pravila import signaly
    df, ind = K.sintetika(300, seed=5)
    drop = list(range(4, 300, 23))
    df, ind = df.drop(index=drop).reset_index(drop=True), ind.drop(index=drop).reset_index(drop=True)
    ist = K.istochnik(df, ind)
    vh = ist.ryad("1d", "osnovnaya", K.T)
    kp = nedelya.postroit(vh, ist.indeks("1d", "osnovnaya", "fajl"))[2]
    nab = signaly.gotovit(ist, K.T, "S1", K.pravila(okno=6, porog=0.8))
    assert (nab.sig != 0).sum() > 10 and set(np.flatnonzero(nab.sig).tolist()) <= set(kp.tolist())
