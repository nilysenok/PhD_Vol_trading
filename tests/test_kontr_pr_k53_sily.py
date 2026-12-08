"""K53: `razryv_otkr.sila` = `atr` (S1), `z_mad` (S1), `polosa_mad` (S2) и `ili.porog_storon` — известные ответы, краевые случаи, честность.
ATR: история из пяти дней, истинные диапазоны 4; 4; 1,5; 1,5; 3,5 (ATR = 2,9 руб., C(D−1) = 101); разрыв s·ATR вниз — покупка при s ≥ порога. MAD: доходности 0,01; −0,01; 0,02; −0,02; 0,10 (σ_MAD = 1,4826·0,02, обычная σ = 0,0474)."""
import numpy as np
import pytest

import kontr_pr_k48 as T48
import kontr_pr_k49 as T49
import kontr_pr_k50 as T50
import kontr_pr_k53 as H
from moex_volatility.kontr.pravila import variant

ATR1 = {"sila": "atr"}


def p_atr(porog, **kw):
    return H.pravila_s(b1=ATR1, okno=5, porog=porog, **kw)


def p_z(sila, porog, **kw):
    return H.pravila_s(b1={"sila": sila}, okno=5, porog=porog, **kw)


def p_pm(porog, sila="polosa_mad"):
    return H.pravila_s("S2", b2={"sila": sila}, okno=5, porog=porog)


# ---- atr ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_atr_izvestnyj_otvet_pokupka_i_prodazha():
    assert H.vhod(H.dd_atr(1.1), p_atr(1.05))[0:3:2] == (72, 1.0) and H.vhod(H.dd_atr(1.1), p_atr(1.15)) is None            # s = 1,1: ≥ 1,05 да, ≥ 1,15 нет
    assert H.vhod(H.dd_atr(1.1, 1), p_atr(1.05))[0:3:2] == (72, -1.0) and H.vhod(H.dd_atr(1.1, 1), p_atr(1.15)) is None
    assert H.vhod(H.dd_atr(1.1), p_atr(1.05))[1] == pytest.approx(101.0 - 1.1 * H.ATR, abs=1e-9)                              # цена входа — открытие


def test_atr_istinnyj_diapazon_s_vcherashnim_zakrytiem():
    """Без вчерашних закрытий (H − L) ATR = 2,7 и s = 1,1·2,9/2,7 = 1,1815: порог 1,15 вошёл бы; с вчерашними закрытиями ATR = 2,9, s = 1,1 — входа нет."""
    assert H.ATR != H.ATR_HL_SREDNEE and 1.1 * H.ATR / H.ATR_HL_SREDNEE > 1.15 > 1.1
    assert H.vhod(H.dd_atr(1.1), p_atr(1.15)) is None


def test_atr_den_d_ne_vhodit_v_okno():
    assert H.vhod(H.dd_atr(1.1, h=140.0, l=60.0), p_atr(1.05))[0] == 72                                                       # размах дня D огромный — ATR по дням до D прежний


def test_atr_porog_po_storonam():
    ps = {"porog_storon": {"dlinnye": 1.05, "korotkie": 1.5}}
    assert H.storona(H.dd_atr(1.1), p_atr(9.0, **ps)) == 1.0 and H.storona(H.dd_atr(1.1, 1), p_atr(9.0, **ps)) is None
    ps = {"porog_storon": {"dlinnye": 1.5, "korotkie": 1.05}}
    assert H.storona(H.dd_atr(1.1), p_atr(9.0, **ps)) is None and H.storona(H.dd_atr(1.1, 1), p_atr(9.0, **ps)) == -1.0


def test_atr_nulevoj_i_neopredelennyj():
    ploskie = [H.pl(100.0)] * 6 + [H.den_d(98.0)]
    assert H.vhod(ploskie, p_atr(0.5)) is None                                                                                # ATR = 0 — сигнала нет
    korotkaya = H.dd_atr(1.1)[3:]
    assert H.vhod(korotkaya, p_atr(0.5)) is None                                                                              # нет окна


def test_atr_okno_ravno_okno_dnej_do_d():
    star = [H.pl(100.0, 200.0, 20.0)] + H.dd_atr(1.1)                                                                         # день до окна с огромным размахом: окно 5 дней D−5 … D−1 его не видит
    assert H.vhod(star, p_atr(1.05))[0:3:2] == (84, 1.0)                                                                       # вход на 12 баров позже (добавлен день), решение прежнее
    vnutri = H.dd_atr(1.1)
    vnutri[1] = H.pl(101.0, 200.0, 20.0)                                                                                       # день D−5 — в окне: ATR вырос
    assert H.vhod(vnutri, p_atr(1.05)) is None


# ---- z_mad, polosa_mad -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_z_mad_izvestnyj_otvet():
    s = H.sigma_mad(H.MAD_R)
    assert s == pytest.approx(1.4826 * 0.02, abs=1e-12)
    z = -0.07 / s                                                                                                              # −2,3607
    assert abs(z + 2.3607) < 1e-3
    assert H.storona(H.dd_mad(-0.07), p_z("z_mad", 2.36)) == 1.0 and H.storona(H.dd_mad(-0.07), p_z("z_mad", 2.37)) is None
    assert H.storona(H.dd_mad(0.07), p_z("z_mad", 2.36)) == -1.0 and H.storona(H.dd_mad(0.07), p_z("z_mad", 2.37)) is None


def test_z_mad_otlichaetsya_ot_obychnogo_z():
    assert H.storona(H.dd_mad(-0.07), p_z("z_mad", 2.0)) == 1.0 and H.storona(H.dd_mad(-0.07), p_z("z", 2.0)) is None      # обычная σ раздута выбросом 0,10: z = −1,476


def test_z_mad_den_d_ne_vhodit_v_okno_i_nulevaya_otsenka():
    dd = H.dd_mad(-0.07)
    assert H.storona(dd, p_z("z_mad", 2.0)) == 1.0                                                                             # окно с днём D дало бы z = −1,57
    ploskie = [H.pl(100.0)] * 6 + [H.den_d(93.0)]
    assert H.storona(ploskie, p_z("z_mad", 1.0)) is None                                                                       # MAD = 0 — сигнала нет


def test_polosa_mad_izvestnyj_otvet_i_otlichie_ot_polosa_doh():
    s = H.sigma_mad(H.MAD_R)                                                                                                   # доходности простые: m = 0,01 (медиана), σ_MAD = 0,02965
    assert H.storona(H.dd_mad(-0.06, True), p_pm(2.3)) == 1.0 and H.storona(H.dd_mad(-0.06, True), p_pm(2.4)) is None          # g < 0,01 − k·σ: −0,0582 да, −0,0612 нет
    assert H.storona(H.dd_mad(0.075, True), p_pm(2.1)) == -1.0 and H.storona(H.dd_mad(0.075, True), p_pm(2.2)) is None        # g > 0,01 + k·σ: 0,0723 да, 0,0752 нет
    assert 0.01 - 2.3 * s > -0.06 > 0.01 - 2.4 * s
    assert H.storona(H.dd_mad(-0.06, True), p_pm(2.0, "polosa_doh")) is None                                                   # средняя 0,02, σ = 0,0474: −0,0749 — входа нет


# ---- ili.porog_storon ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
ILI = {"sila": "polosa_doh", "okno": 5, "porog": 2.0}


def p_ili(ili_ps=None, main=9.0):
    ili = {**ILI, **({} if ili_ps is None else {"porog_storon": ili_ps})}
    return H.pravila_s(b1=ATR1, okno=5, porog=2.0, porog_storon={"dlinnye": main, "korotkie": main}, ili=ili)


def test_ili_porog_storon_zadayot_svoi_porogi_usloviya_ili():
    dd = H.dd_atr(1.1)
    assert H.storona(dd, p_ili({"dlinnye": 2.0, "korotkie": 2.0})) == 1.0                    # основные пороги 9 — atr молчит, `ili` со своими порогами 2,0 — покупка
    assert H.storona(dd, p_ili({"dlinnye": 6.0, "korotkie": 2.0})) is None                   # у `ili` порог покупки 6 — покупки нет
    assert H.storona(H.dd_atr(1.1, 1), p_ili({"dlinnye": 2.0, "korotkie": 6.0})) is None


def test_ili_bez_svoih_porogov_beryot_obshchie_kak_prezhde():
    assert H.storona(H.dd_atr(1.1), p_ili(None, main=2.0)) == 1.0                              # общие 2,0: atr (1,1 < 2) молчит, `ili` (polosa_doh) — покупка
    assert H.storona(H.dd_atr(1.1), p_ili(None, main=6.0)) is None                             # общие 6,0 — обе стороны молчат


def test_ili_porog_storon_ne_menyaet_osnovnye_porogi():
    ps = {"dlinnye": 9.0, "korotkie": 9.0}
    p = H.pravila_s(b1=ATR1, okno=5, porog=2.0, porog_storon={"dlinnye": 1.05, "korotkie": 1.5}, ili={**ILI, "porog_storon": ps})
    assert H.storona(H.dd_atr(1.1), p) == 1.0 and H.storona(H.dd_atr(1.1, 1), p) is None


# ---- честность: порча баров после открытия первого бара дня D и следующих дней не меняет отбор и цену входа ----------------------------------------------------------------------------------------------
CASES = [("atr", p_atr(1.05), H.dd_atr(1.1)), ("z_mad", p_z("z_mad", 2.0), H.dd_mad(-0.07)), ("polosa_mad", p_pm(2.0), H.dd_mad(-0.06, True))]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("e", [0, 1])
@pytest.mark.parametrize("imya,p,dd", CASES, ids=[c[0] for c in CASES])
def test_chestnost_porcha_posle_resheniya(imya, p, dd, e, seed):
    dd = dd + [H.pl(100.0)]                                                                   # день D+1
    ref = H.vhod(dd, p, e)
    assert ref is not None
    isp = T50.isportit(dd, 6, e + 2, seed)
    assert H.vhod(isp, p, e) == ref


def test_kontrol_otkrytie_dnya_d_i_proshlye_dni_menyayut_otbor():
    assert H.vhod(H.dd_atr(1.1), p_atr(1.05)) != H.vhod(H.dd_atr(1.3), p_atr(1.05))           # другое открытие — другая цена входа
    dd = H.dd_atr(1.1)
    dd[5] = H.pl(101.0, 130.0, 80.0)                                                           # вчерашний размах огромный — ATR вырос, s < порога
    assert H.vhod(dd, p_atr(1.05)) is None
    dd = H.dd_mad(-0.07)
    dd[2] = H.pl(80.0)                                                                         # размах доходностей в окне вырос (σ_MAD ≈ 0,13): z ≈ −0,5 — входа нет
    assert H.vhod(dd, p_z("z_mad", 2.0)) is None and H.vhod(H.dd_mad(-0.07), p_z("z_mad", 2.0)) is not None


def test_sila_gruzitsya_i_otvergaetsya_po_stratgii():
    assert p_atr(1.0).razryv_otkr.sila == "atr" and p_z("z_mad", 2.0).razryv_otkr.sila == "z_mad" and p_pm(2.0).razryv_otkr.sila == "polosa_mad"
    for b1, b2 in (({}, {"sila": "atr"}), ({}, {"sila": "z_mad"}), ({"sila": "polosa_mad"}, {})):
        with pytest.raises(variant.VariantOshibka):
            H.pravila_s(b1=b1, b2=b2, okno=5, porog=2.0)
