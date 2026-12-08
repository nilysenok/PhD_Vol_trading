"""K48, `razryv_otkr.zapret_korotkih`: в календарные дни периодов запрета (границы включены) короткая сделка не открывается, длинная — открывается; `maks_signalov` считает сигналы до отбора;
периоды читаются из файла фактов (`zapret_korotkih.FAJL`)."""
import numpy as np
import pytest

import kontr_pr_k28 as K
import kontr_pr_k47 as T7
import kontr_pr_k48 as T
from moex_volatility.kontr.pravila import razryv_otkr, zapret_korotkih as zk, vnutridnevnye as vn

P = T.S1(zapret_korotkih=True)
P0 = T.S1()


def sd(den, X, p=P):
    return T.sdelki(T.ist_dat(T.dni_zakr(K.ISTORIYA, den), X), p)


def fajl(tmp_path, *pary):
    f = tmp_path / "z.csv"
    f.write_text("data_nachala,data_konca,chto,istochnik\n" + "".join(f"{a},{b},x,y\n" for a, b in pary), encoding="utf-8")
    return f


@pytest.mark.parametrize("X,zapret", [("2022-02-23", False), ("2022-02-24", True), ("2022-02-25", True), ("2022-04-01", True), ("2022-05-30", True), ("2022-05-31", True), ("2022-06-01", False), ("2015-03-02", False)])
def test_nastoyashchij_fajl_korotkaya_ne_otkryvaetsya_v_period_dlinnaya_otkryvaetsya(X, zapret):
    assert len(sd(T7.kr(), X)) == (0 if zapret else 1)
    assert len(sd(T7.dl(), X)) == 1                                      # длинная — всегда


@pytest.mark.parametrize("X", ["2022-02-24", "2022-05-31", "2015-03-02"])
def test_bez_polya_korotkaya_otkryvaetsya_vsegda(X):
    assert len(sd(T7.kr(), X, P0)) == 1 and len(sd(T7.kr(), X, T.S1(zapret_korotkih=None))) == 1


@pytest.mark.parametrize("X,zapret", [("2030-01-09", False), ("2030-01-10", True), ("2030-01-11", True), ("2030-01-12", True), ("2030-01-13", False)])
def test_granicy_perioda_vklyucheny_s_obeih_storon(tmp_path, monkeypatch, X, zapret):
    monkeypatch.setattr(zk, "FAJL", fajl(tmp_path, ("2030-01-10", "2030-01-12")))
    assert len(sd(T7.kr(), X)) == (0 if zapret else 1)


def test_period_iz_odnogo_dnya_i_dva_perioda(tmp_path, monkeypatch):
    monkeypatch.setattr(zk, "FAJL", fajl(tmp_path, ("2030-01-10", "2030-01-10"), ("2030-02-01", "2030-02-03")))
    assert [len(sd(T7.kr(), X)) for X in ("2030-01-09", "2030-01-10", "2030-01-11", "2030-01-31", "2030-02-02", "2030-02-04")] == [1, 0, 1, 1, 0, 1]
    assert zk.periody() == ((int(np.datetime64("2030-01-10", "D").astype(np.int64)),) * 2, (int(np.datetime64("2030-02-01", "D").astype(np.int64)), int(np.datetime64("2030-02-03", "D").astype(np.int64))))


def test_pustoj_fajl_nichego_ne_menyaet(tmp_path, monkeypatch):
    monkeypatch.setattr(zk, "FAJL", fajl(tmp_path))
    assert len(sd(T7.kr(), "2022-03-01")) == 1


def test_maks_signalov_schitaet_signaly_do_otbora():
    ist = T.ist_dat(T.dni_zakr(K.ISTORIYA, T7.kr()), "2022-03-01")
    sch = razryv_otkr.chislo_signalov(ist, P, False, "osnovnaya", None)
    assert sum(sch.values()) == 1                                         # короткий сигнал в день запрета в счёте остаётся
    p = T.S1(zapret_korotkih=True, maks_signalov=1)
    assert T.sdelki(ist, p, chislo={k: 2 for k in sch}) == [] and T.sdelki(ist, p, chislo=sch) == []      # сделки нет в обоих случаях (запрет); длинная при счёте ≤ 1:
    ist = T.ist_dat(T.dni_zakr(K.ISTORIYA, T7.dl()), "2022-03-01")
    sch = razryv_otkr.chislo_signalov(ist, p, False, "osnovnaya", None)
    assert len(T.sdelki(ist, p, chislo=sch)) == 1 and T.sdelki(ist, p, chislo={k: 2 for k in sch}) == []


def test_file_faktov_lezhit_i_sovpadaet_s_periodom_v_kartochke():
    (a, b), = zk.periody()
    assert (np.datetime64(int(a), "D"), np.datetime64(int(b), "D")) == (np.datetime64("2022-02-24"), np.datetime64("2022-05-31"))
    assert len(zk.hesh_fajla()) == 64
