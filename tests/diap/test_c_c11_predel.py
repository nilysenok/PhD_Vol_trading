"""Ц13г: предел убытка на день (C_KONTRAKT_DOP4.md, раздел 4): `c_predel_dnya.primenit` и шаг 5 `c_posle.schitat`.

Данные — синтетика с известным ответом. Часть 1 — `primenit` напрямую (шесть часовых баров: D1 — индексы 0…3, D2 — 4…5; сетка = индекс бара);
часть 2 — сквозной счёт `c_posle.schitat` на 61 баре M10 (D1 — 0…53, D2 — 54…60; события подставлены вместо `c_signaly.sobytiya`).
Поле `predel_ubytka_dnya_pct` в `c_variant.normalizovat` добавляет лист в: до его слияния канон собирается руками (ключ дописывается к
результату `normalizovat`), код причины 8 при необходимости добавляется в `c_ispolnenie.PRICHINY` подменой (стык в ↔ г).
Мутации (подкладываются в копии каталога, C_DIAP_SKRIPTY): без деления на `razmer`; без ночного разрыва; закрытие на баре t; входы после
срабатывания остаются; доля от вложенного (делитель — число открытых бумаг); строго `<` без допуска.
"""
import os
import sys
from math import log
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dvizhok as D  # noqa: E402
import c_ispolnenie as E  # noqa: E402
import c_otbor as O  # noqa: E402
import c_posle as P  # noqa: E402
import c_predel_dnya as PD  # noqa: E402
import c_signaly as S  # noqa: E402
import c_variant as V  # noqa: E402
import test_c_c4 as C4  # noqa: E402
import test_c_posle as TP  # noqa: E402

KOM = 0.0005
PRICHINY_PRI_IMPORTE = list(E.PRICHINY)   # до подмены фикстурой
H =["2021-03-01 10:00", "2021-03-01 11:00", "2021-03-01 12:00", "2021-03-01 13:00", "2021-03-02 10:00", "2021-03-02 11:00"]
NOCH = {"strategiya": "S6", "tf": "M10", "perenos": True, "derzhat_dnej": 1, "vyhod_uroven": False, "storony": "long",
        "okno_vhoda": ["10:00", "18:00"]}


@pytest.fixture(autouse=True)
def _svoi_moduli(monkeypatch):
    for imya, m in (("c_variant", V), ("c_signaly", S), ("c_ispolnenie", E), ("c_dvizhok", D), ("c_otbor", O), ("c_posle", P),
                    ("c_predel_dnya", PD)):
        monkeypatch.setitem(sys.modules, imya, m)
    if len(E.PRICHINY) < 9:   # стык с листом в: девятая причина появится в PRICHINY после слияния
        monkeypatch.setattr(E, "PRICHINY", np.append(E.PRICHINY, "predel_dnya"))


# ---------- часть 1: primenit напрямую ----------

def rynok(**lenty):
    """lenty: бумага → (o, c) [+ extra] на шести барах H (D1: 0…3, D2: 4…5) или своё время `vr=`."""
    dfs = {}
    for t, v in lenty.items():
        o, c, *ekstra = v
        vr = ekstra[0] if ekstra else H
        dfs[t] = C4.kadry(vr, o, c, **(ekstra[1] if len(ekstra) > 1 else {}))
    return C4.rynok_iz(dfs)


def ploskaya(n=6, cena=100.0):
    return np.full(n, cena)


def lenta_padeniya(bar, cena=80.0, n=6):
    """open = 100 везде; close = 100 до бара `bar` включительно, кроме самого бара (close[bar] = cena), далее open = close = cena."""
    o, c = ploskaya(n), ploskaya(n)
    c[bar] = cena
    o[bar + 1:], c[bar + 1:] = cena, cena
    return o, c


def pz(*z):
    return np.array(z, dtype=np.float64)


def kd(*k):
    return np.array(k, dtype=np.int8)


def test_summa_na_zakrytii_t_nuli_s_t_plus_1_prichina_na_bare_t_komissiya_zakrytiya():
    r = rynok(A=lenta_padeniya(1), B=(ploskaya(), ploskaya()))
    poz, kod = PD.primenit(r, {"A": pz(*[1] * 6), "B": pz(*[1] * 6)}, {"A": kd(0, 0, 0, 0, 0, 1), "B": kd(0, 0, 0, 0, 0, 1)}, 1.0, 1.0)
    for t in "AB":   # S(1) = (−2·0,0005 + ln 0,8)/17 ≈ −1,32 % ≤ −1 %: бары 2 и далее — нули, включая продолжение на D2
        assert list(poz[t]) == [1, 1, 0, 0, 0, 0]
        assert list(kod[t]) == [0, PD.PREDEL_DNYA, 0, 0, 0, 0]          # код конца отрезка (бар 5) снят
    net = E.v_dni(r["bary"]["A"], poz["A"])["net"].sum()
    assert net == pytest.approx(log(0.8) - 2 * KOM, abs=1e-12)          # вход и закрытие по комиссии 0,0005·|Δpoz|


def test_komissiya_vhoda_vhodit_v_rezultat_dnya():
    o, c = ploskaya(), ploskaya()
    c[1] = 100 * np.exp(-0.0014)                                        # тело −0,0014: без комиссии −0,0014/17 > −0,01 %; с комиссией −0,0019/17
    r = rynok(A=(o, c))
    poz, _ = PD.primenit(r, {"A": pz(*[1] * 6)}, {"A": kd(*[0] * 6)}, 0.01, 1.0)
    assert list(poz["A"]) == [1, 1, 0, 0, 0, 0]
    poz2, _ = PD.primenit(r, {"A": pz(*[1] * 6)}, {"A": kd(*[0] * 6)}, 0.012, 1.0)   # порог 0,0012·17 = 0,0204 > 0,0019: нет
    assert list(poz2["A"]) == [1] * 6


def test_vhod_pozzhe_v_etot_den_snyat_na_sleduyushchij_den_est_den_schitaetsya_po_urezannym():
    oa, ca = lenta_padeniya(1)
    oa[4], ca[4] = 100.0, 10.0                                          # D2: обвал A — по исходной позиции сработал бы и на D2
    oa[5], ca[5] = 10.0, 10.0
    r = rynok(A=(oa, ca), B=(ploskaya(), ploskaya()), C=(ploskaya(), ploskaya()))
    poz, kod = PD.primenit(r, {"A": pz(*[1] * 6), "B": pz(0, 0, 0, 1, 1, 1), "C": pz(0, 0, 1, 1, 0, 1)},
                           {"A": kd(0, 0, 0, 0, 0, 1), "B": kd(*[0] * 6), "C": kd(0, 0, 0, 1, 0, 0)}, 1.0, 1.0)
    assert list(poz["A"]) == [1, 1, 0, 0, 0, 0]
    assert list(poz["B"]) == [0] * 6                                    # вход на баре 3 после τ* = 1 снят вместе с ночным продолжением
    assert list(poz["C"]) == [0, 0, 0, 0, 0, 1]                         # отрезок D1 снят, вход на D2 есть (A уже нулевая: D2 не срабатывает)
    assert list(kod["C"]) == [0] * 6                                    # код целиком снятого отрезка снят


def test_nochnoj_razryv_vhodit_v_rezultat_dnya():
    o, c = ploskaya(), ploskaya()
    o[4:], c[4:] = 80.0, 80.0                                           # D2 открывается на 80 при закрытии D1 100; тело и комиссия 0
    r = rynok(A=(o, c))
    poz, kod = PD.primenit(r, {"A": pz(0, 0, 1, 1, 1, 1)}, {"A": kd(*[0] * 6)}, 1.0, 1.0)
    assert list(poz["A"]) == [0, 0, 1, 1, 1, 0] and list(kod["A"]) == [0, 0, 0, 0, PD.PREDEL_DNYA, 0]   # ln 0,8/17 = −1,31 %


def test_razryv_pri_zakrytii_nochnoj_pozicii_na_otkrytii_vhodit_v_rezultat_dnya_vhody_togo_zhe_dnya_snyaty():
    """Ц15в, раздел 4 ДОП4: «позиция, перешедшая через ночь, входит разрывом от закрытия своего последнего бара прошлого дня» — и тогда,
    когда она закрывается по открытию первого бара D (poz[t] = 0 на этом баре). A: ночная позиция (бары 2–3), D2 открывается на 90 при
    закрытии D1 100: ln 0,9/17 = −0,62 % ≤ −0,5 % → τ* = 4 (первый бар D2). B входит на баре 5 (после τ*) — вход снят."""
    o, c = ploskaya(), ploskaya()
    o[4:], c[4:] = 90.0, 90.0                                           # тело и комиссия двух баров D2 нулевые, только разрыв −10 % на баре 4
    r = rynok(A=(o, c), B=(ploskaya(), ploskaya()))
    poz, kod = PD.primenit(r, {"A": pz(0, 0, 1, 1, 0, 0), "B": pz(0, 0, 0, 0, 0, 1)},
                           {"A": kd(*[0] * 6), "B": kd(*[0] * 6)}, 0.5, 1.0)
    assert list(poz["A"]) == [0, 0, 1, 1, 0, 0] and not kod["A"].any()   # A уже закрыта: нечего снимать, продолжения нет
    assert list(poz["B"]) == [0] * 6 and not kod["B"].any()              # без разрыва A сумма дня 0 и вход B остался бы
    poz2, _ = PD.primenit(r, {"A": pz(0, 0, 1, 1, 0, 0), "B": pz(0, 0, 0, 0, 0, 1)}, {"A": kd(*[0] * 6), "B": kd(*[0] * 6)}, 0.7, 1.0)
    assert list(poz2["B"]) == [0, 0, 0, 0, 0, 1]                        # порог 0,7 % выше разрыва 0,62 %: не срабатывает


def test_otrezok_nachinayushchijsya_na_sleduyushchij_den_ne_snimaetsya():
    """Ц15в, раздел 4 ДОП4: «отрезки, начинающиеся в следующие дни, не трогаются». Предел срабатывает на D1 (A падает на баре 1,
    τ* = 1); у B вход по открытию бара 4 (первый бар D2), на D1 у B позиции нет: p[3] = 0, p[4] = 1 — отрезок целиком в D2."""
    r = rynok(A=lenta_padeniya(1), B=(ploskaya(), ploskaya()))
    poz, kod = PD.primenit(r, {"A": pz(*[1] * 6), "B": pz(0, 0, 0, 0, 1, 1)},
                           {"A": kd(0, 0, 0, 0, 0, 1), "B": kd(0, 0, 0, 0, 0, 1)}, 1.0, 1.0)
    assert list(poz["A"]) == [1, 1, 0, 0, 0, 0] and kod["A"][1] == PD.PREDEL_DNYA   # предел на D1 сработал
    assert list(poz["B"]) == [0, 0, 0, 0, 1, 1]                         # отрезок со следующего дня остался
    assert list(kod["B"]) == [0, 0, 0, 0, 0, 1]                         # и его код конца не снят


def test_nochnoj_dividend_vhodit_v_rezultat_dnya_i_porog_rovno_srabatyvaet():
    div = np.zeros(6)
    div[4] = 0.17                                                       # короткая платит 1,0·0,17; −0,17/17 = −0,01 ровно, тело и разрыв 0
    r = rynok(A=(ploskaya(), ploskaya(), H, {"div": div}))
    poz, kod = PD.primenit(r, {"A": pz(*[-1] * 6)}, {"A": kd(*[0] * 6)}, 1.0, 1.0)
    assert list(poz["A"]) == [-1, -1, -1, -1, -1, 0] and kod["A"][4] == PD.PREDEL_DNYA
    poz2, _ = PD.primenit(r, {"A": pz(*[-1] * 6)}, {"A": kd(*[0] * 6)}, 1.001, 1.0)   # порог чуть выше потери — не срабатывает
    assert list(poz2["A"]) == [-1] * 6


def test_ubytok_chut_menshe_poroga_na_1e_9_kapitala_ne_srabatyvaet_rovno_porog_srabatyvaet():
    """S_D = −X + 1e-9 (X = 1 % капитала): допуск EPS = 1e-12 это не ловит; ровно −X — срабатывает (раздел 4 контракта)."""
    def prognat(div_a):
        div = np.zeros(6)
        div[4] = div_a                                                  # короткая платит 1,0·div_a; S_D = −div_a/17, тело и разрыв 0
        r = rynok(A=(ploskaya(), ploskaya(), H, {"div": div}))
        return PD.primenit(r, {"A": pz(*[-1] * 6)}, {"A": kd(*[0] * 6)}, 1.0, 1.0)
    poz, kod = prognat(0.17 - 17e-9)                                    # S_D = −0,01 + 1e-9: по модулю чуть меньше порога
    assert list(poz["A"]) == [-1] * 6 and not kod["A"].any()
    poz, kod = prognat(0.17)                                            # ровно −0,01
    assert list(poz["A"]) == [-1, -1, -1, -1, -1, 0] and kod["A"][4] == PD.PREDEL_DNYA


def test_bumaga_bez_bara_v_den_srabatyvaniya_zakryvaetsya_po_otkrytiyu_svoego_sleduyushchego_bara():
    vr3 = ["2021-03-01 10:00", "2021-03-01 11:00", "2021-03-01 12:00", "2021-03-02 10:00", "2021-03-02 11:00", "2021-03-03 10:00"]
    oa, ca = ploskaya(), ploskaya()
    oa[3:], ca[3:] = 80.0, 80.0                                         # у A на D2 разрыв вниз; B в D2 не торгуется (бары D1 и D3)
    ob = ploskaya(4)
    r = rynok(A=(oa, ca, vr3), B=(ob, ob.copy(), [vr3[0], vr3[1], vr3[2], vr3[5]]))
    poz, kod = PD.primenit(r, {"A": pz(*[1] * 6), "B": pz(*[1] * 4)}, {"A": kd(*[0] * 6), "B": kd(*[0] * 4)}, 1.0, 1.0)
    assert list(poz["A"]) == [1, 1, 1, 1, 0, 0] and kod["A"][3] == PD.PREDEL_DNYA
    assert list(poz["B"]) == [1, 1, 1, 0] and kod["B"][2] == PD.PREDEL_DNYA


def test_razmer_polovina_te_zhe_sdelki_poziciya_vdvoe_men_she_porog_v_procentah_kapitala_pri_razmer_1():
    r = rynok(A=lenta_padeniya(1), B=(ploskaya(), ploskaya()))
    k = {"A": kd(*[0] * 6), "B": kd(*[0] * 6)}
    p1, k1 = PD.primenit(r, {"A": pz(*[1] * 6), "B": pz(*[1] * 6)}, k, 1.0, 1.0)
    p5, k5 = PD.primenit(r, {"A": pz(*[0.5] * 6), "B": pz(*[0.5] * 6)}, k, 1.0, 0.5)
    for t in "AB":
        np.testing.assert_array_equal(p5[t], 0.5 * p1[t])
        np.testing.assert_array_equal(k5[t], k1[t])
        assert E.v_dni(r["bary"][t], p5[t])["net"].sum() == pytest.approx(0.5 * E.v_dni(r["bary"][t], p1[t])["net"].sum(), abs=1e-12)


def test_maly_ubytok_ne_srabatyvaet_porog_otnositsya_k_kapitalu_17_bumag_a_ne_k_otkrytym():
    r = rynok(A=lenta_padeniya(1, 97.0), B=(ploskaya(), ploskaya()))   # (−0,001 + ln 0,97)/17 = −0,19 %: не −1 %, а при делителе 2 было бы −1,6 %
    poz = {"A": pz(*[1] * 6), "B": pz(*[1] * 6)}
    kod = {"A": kd(0, 0, 0, 0, 0, 1), "B": kd(*[0] * 6)}
    p, k = PD.primenit(r, poz, kod, 1.0, 1.0)
    for t in "AB":
        np.testing.assert_array_equal(p[t], poz[t])
        np.testing.assert_array_equal(k[t], kod[t])


def test_vhodnye_massivy_ne_menyayutsya_bez_srabatyvaniya_vozvrat_ravnyj_vhodu():
    r = rynok(A=(ploskaya(), ploskaya()))
    poz, kod = {"A": pz(0, 1, 1, 0, 1, 0)}, {"A": kd(0, 0, 3, 0, 0, 0)}
    p, k = PD.primenit(r, poz, kod, 5.0, 1.0)
    np.testing.assert_array_equal(p["A"], poz["A"])
    np.testing.assert_array_equal(k["A"], kod["A"])
    r2 = rynok(A=lenta_padeniya(1), B=(ploskaya(), ploskaya()))
    poz2, kod2 = {"A": pz(*[1] * 6), "B": pz(*[1] * 6)}, {"A": kd(*[0] * 6), "B": kd(*[0] * 6)}
    PD.primenit(r2, poz2, kod2, 1.0, 1.0)
    assert list(poz2["A"]) == [1] * 6 and not kod2["A"].any()          # вход не изменён: возврат — копии


@pytest.mark.parametrize("padenie_ranshe", [True, False])
def test_porcha_cen_posle_T_ne_menyaet_pozicij_i_kodov_do_T(padenie_ranshe):
    def prognat(porcha):
        o, c = lenta_padeniya(1) if padenie_ranshe else (ploskaya(), ploskaya())
        if porcha:    # все бары с началом ≥ T (индекс 3): обвал и мусор
            o[3:], c[3:] = [100.0, 300.0, 1.0], [30.0, 5.0, 900.0]
        r = rynok(A=(o, c), B=(ploskaya(), ploskaya()))
        return PD.primenit(r, {"A": pz(*[1] * 6), "B": pz(*[1] * 6)}, {"A": kd(*[0] * 6), "B": kd(*[0] * 6)}, 1.0, 1.0)
    (p0, k0), (p1, k1) = prognat(False), prognat(True)
    for t in "AB":
        np.testing.assert_array_equal(p0[t][:3], p1[t][:3])
        np.testing.assert_array_equal(k0[t][:3], k1[t][:3])


# ---------- часть 2: сквозной счёт c_posle.schitat на M10 ----------

def lenta61(bar=None, cena=70.0):
    """open = close = 100; с бара `bar` close = cena (open = 100 на самом баре, далее open = close = cena)."""
    o, c = np.full(61, 100.0), np.full(61, 100.0)
    if bar is not None:
        c[bar] = cena
        o[bar + 1:], c[bar + 1:] = cena, cena
    return o, c


def schet(monkeypatch, lenty, spec, predel=None, **kw):
    """lenty: бумага → (o, c) на 61 баре; spec: бумага → {индекс бара события: (знак, сила)}. Канон — `normalizovat` + поле Ц13г."""
    r = C4.rynok_iz({t: TP.lenta(*oc) for t, oc in lenty.items()})
    r["tf"] = "M10"
    tab = {id(r["bary"][t]): C4.ev(61, sp) for t, sp in spec.items()}
    monkeypatch.setattr(S, "sobytiya", lambda bary, op_k: tab.get(id(bary), C4.ev(len(bary))))
    op = V.normalizovat({**NOCH, **kw})
    if predel is not None:
        op["predel_ubytka_dnya_pct"] = predel
    poz, sd = P.schitat(r, op)
    return r, poz, sd


def test_skvoznoj_vhod_pozzhe_snyat_na_sleduyushchij_den_est_prichina_predel_dnya_net_po_komissii(monkeypatch):
    o, c = lenta61(20)
    spec = {"A": {10: (1, 1.0)}, "B": {30: (1, 1.0)}, "C": {55: (1, 1.0)}}
    r, poz, sd = schet(monkeypatch, {"A": (o, c), "B": lenta61(), "C": lenta61()}, spec, predel=1.0)
    ozhid = np.zeros(61)
    ozhid[11:21] = 1.0
    np.testing.assert_array_equal(poz["A"], ozhid)
    assert not poz["B"].any()                                           # вход B на баре 31 (после τ* = 20) снят, до конца отрезка — тоже
    assert [(s.ticker, s.vhod) for s in sd.itertuples()] == [("A", TP.vremya()[11]), ("C", TP.vremya()[56])]   # вход C на D2 есть
    a = sd[sd["ticker"] == "A"].iloc[0]
    assert a["vyhod"] == TP.vremya()[21] and a["prichina"] == "predel_dnya"
    assert a["rezultat"] == pytest.approx(TP.net_ruchnoj(o, c, ozhid), abs=1e-12)
    assert sd[sd["ticker"] == "C"].iloc[0]["prichina"] == "otkryta"


def test_skvoznoj_nochnaya_poziciya_s_razryvom_zakryta_do_konca_otrezka(monkeypatch):
    o, c = lenta61(53, 100.0)
    o[54:], c[54:] = 70.0, 70.0                                         # D2 открывается на 70, закрытие D1 100
    spec = {"A": {47: (1, 1.0)}, "B": {56: (1, 1.0)}}
    _, poz0, sd0 = schet(monkeypatch, {"A": (o, c), "B": lenta61()}, spec)           # контроль: без предела A держит до конца, B входит
    assert poz0["A"][48:].all() and poz0["B"][57] == 1 and set(sd0["prichina"]) == {"otkryta"}
    _, poz, sd = schet(monkeypatch, {"A": (o, c), "B": lenta61()}, spec, predel=1.0)
    ozhid = np.zeros(61)
    ozhid[48:55] = 1.0
    np.testing.assert_array_equal(poz["A"], ozhid)                      # решение на закрытии бара 54, нуль с бара 55
    assert not poz["B"].any()                                           # вход на D2 после срабатывания снят
    assert list(sd["ticker"]) == ["A"] and sd.iloc[0]["prichina"] == "predel_dnya" and sd.iloc[0]["vyhod"] == TP.vremya()[55]


def test_skvoznoj_razmer_polovina_te_zhe_sdelki_rezultat_vdvoe_men_she(monkeypatch):
    o, c = lenta61(20)
    spec = {"A": {10: (1, 1.0)}, "B": {55: (1, 1.0)}}
    _, _, sd1 = schet(monkeypatch, {"A": (o, c), "B": lenta61()}, spec, predel=1.5)
    _, _, sd5 = schet(monkeypatch, {"A": (o, c), "B": lenta61()}, spec, predel=1.5, razmer=0.5)
    assert list(sd1["prichina"]) == list(sd5["prichina"]) == ["predel_dnya", "otkryta"]
    assert list(sd1["vyhod"].astype(str)) == list(sd5["vyhod"].astype(str))
    np.testing.assert_allclose(sd5["rezultat"].to_numpy(), 0.5 * sd1["rezultat"].to_numpy(), atol=1e-12)


def test_bez_polya_pobitno_prezhnij_schet_i_nuzhen_tolko_s_polem(monkeypatch):
    o, c = lenta61(20)
    spec = {"A": {10: (1, 1.0)}, "B": {30: (1, 1.0)}}
    r, poz, sd = schet(monkeypatch, {"A": (o, c), "B": lenta61()}, spec)
    op = V.normalizovat(NOCH)
    assert not P.nuzhen(op) and P.nuzhen({**op, "predel_ubytka_dnya_pct": 1.0})
    rez = D.poschitat(r, op, s_poziciyami=True)                         # прежний путь (ядро), нужен ли шаг после ядра — решает nuzhen
    for t in "AB":
        np.testing.assert_array_equal(poz[t], rez["pozicii"][rez["pozicii"]["ticker"] == t]["poz"].to_numpy())
    poz_n, sd_n = P.schitat(r, {**op, "predel_ubytka_dnya_pct": None})
    for t in "AB":
        np.testing.assert_array_equal(poz_n[t], poz[t])
    assert sd_n.equals(sd)


def test_skvoznoj_cherez_poschitat_pole_v_opisanii_prichina_v_sdelkah(monkeypatch):
    try:
        opisanie = {**NOCH, "predel_ubytka_dnya_pct": 1.0}
        V.normalizovat(opisanie)
    except V.OtkazVarianta:
        pytest.skip("поле `predel_ubytka_dnya_pct` ещё не принято `c_variant` (лист в)")
    o, c = lenta61(20)
    r = C4.rynok_iz({"A": TP.lenta(o, c), "B": TP.lenta(*lenta61())})
    r["tf"] = "M10"
    tab = {id(r["bary"]["A"]): C4.ev(61, {10: (1, 1.0)}), id(r["bary"]["B"]): C4.ev(61, {30: (1, 1.0)})}
    monkeypatch.setattr(S, "sobytiya", lambda bary, op_k: tab.get(id(bary), C4.ev(len(bary))))
    rez = D.poschitat(r, opisanie, s_poziciyami=True)
    assert list(rez["sdelki"]["ticker"]) == ["A"] and rez["sdelki"].iloc[0]["prichina"] == "predel_dnya"
    assert V.hash_opisaniya(opisanie) != V.hash_opisaniya(NOCH)           # заданное поле входит в хэш; без него — прежний канон


def test_kod_prichiny_8_soglasovan_s_c_ispolnenie_kogda_ona_tam_est():
    if len(PRICHINY_PRI_IMPORTE) < 9:
        pytest.skip("девятая причина ещё не добавлена листом в")
    assert PD.PREDEL_DNYA == 8 and PRICHINY_PRI_IMPORTE[8] == "predel_dnya"
