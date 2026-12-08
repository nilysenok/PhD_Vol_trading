"""K60, `razryv_otkr.bez_bumag`: сигналы названных бумаг не дают сделок (обе стороны, все дни); в счёт `maks_signalov` они входят (одиночность считается по всему составу); списки S1 и S2 независимы."""
import pytest

import kontr_pr_k28 as K
import kontr_pr_k51 as T
import kontr_pr_k60 as H
from moex_volatility.kontr.pravila import bez_bumag as bb

Z = H.Z17                                           # AFLT, LKOH, SBER — разрыв вниз в день D (длинные)
ZK = {t: 3.0 for t in Z}                            # то же вверх (короткие)


def sdelki17(z, e=0, **kw):
    return T.sd17(T.dni17(z), T.pravila(**kw), e=e)


@pytest.mark.parametrize("e", [0, 1])
def test_isklyuchennye_bumagi_ne_torguyut_ostalnye_da(e):
    assert sdelki17(Z, e) == {"AFLT": 1.0, "LKOH": 1.0, "SBER": 1.0}                              # контроль: без поля
    assert sdelki17(Z, e, bez_bumag=["AFLT"]) == {"LKOH": 1.0, "SBER": 1.0}
    assert sdelki17(Z, e, bez_bumag=["AFLT", "SBER"]) == {"LKOH": 1.0}
    assert sdelki17(Z, e, bez_bumag=["AFLT", "LKOH", "SBER"]) == {}


@pytest.mark.parametrize("e", [0, 1])
def test_obe_storony_i_vse_dni(e):
    assert sdelki17(ZK, e, bez_bumag=["LKOH"]) == {"AFLT": -1.0, "SBER": -1.0}
    x = T.baru17(T.istochnik(T.dni17(Z)), T.pravila(bez_bumag=["AFLT"]))
    assert len(x[3][e]["AFLT"][0]) == 0 and len(x[3][e]["LKOH"][0]) == 1                          # по исключённой — ни одной сделки за весь ряд


@pytest.mark.parametrize("e", [0, 1])
def test_signaly_isklyuchennoj_bumagi_vhodyat_v_schet_maks_signalov(e):
    """Три сигнала, `maks_signalov` 2: 3 > 2 — сделок нет ни по одной бумаге, хотя без исключённой остаётся два; при 3 — торгуют две."""
    assert sdelki17(Z, e, maks_signalov=2, bez_bumag=["AFLT"]) == {}
    assert sdelki17(Z, e, maks_signalov=3, bez_bumag=["AFLT"]) == {"LKOH": 1.0, "SBER": 1.0}
    assert sdelki17({"LKOH": -3.0, "SBER": -3.0}, e, maks_signalov=2, bez_bumag=["AFLT"]) == {"LKOH": 1.0, "SBER": 1.0}      # контроль: без сигнала AFLT — два


@pytest.mark.parametrize("e", [0, 1])
def test_spiski_s1_i_s2_nezavisimy(e):
    """Список S2 не действует на S1, список S1 — на S2 (каждый блок читает своё поле)."""
    b1 = {**T.blok20(), "bez_bumag": ["AFLT"]}
    b2 = {**T.blok20(), "sila": "polosa_doh", "bez_bumag": ["LKOH", "SBER"]}
    v = K.variant_(K.pravila_d("razryv_otkr", b1, "obe"), K.pravila_d("razryv_otkr", b2, "obe"))
    assert v.S1.razryv_otkr.bez_bumag == ("AFLT",) and v.S2.razryv_otkr.bez_bumag == ("LKOH", "SBER")
    assert T.sd17(T.dni17(Z), v.S1, e=e) == {"LKOH": 1.0, "SBER": 1.0}
    v2 = K.variant_(K.pravila_d("razryv_otkr", T.blok20(), "obe"), K.pravila_d("razryv_otkr", b2, "obe"))
    assert v2.S1.razryv_otkr.bez_bumag is None and T.sd17(T.dni17(Z), v2.S1, e=e) == {"AFLT": 1.0, "LKOH": 1.0, "SBER": 1.0}


def test_isklyucheno_tolko_iz_spiska():
    r = T.pravila(bez_bumag=["AFLT", "SBER"]).razryv_otkr
    assert [t for t in H.BUMAGI if bb.isklyucheno(r, t)] == ["AFLT", "SBER"]
    assert not any(bb.isklyucheno(T.pravila().razryv_otkr, t) for t in H.BUMAGI)
