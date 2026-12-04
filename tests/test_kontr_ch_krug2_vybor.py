"""K8: новые виды выбора круга 2 на известном ответе (плато, Кальмар, наименьшая просадка, сжатие, общие с допуском по экспозиции, допуск бумаги) и быстрая экспозиция."""
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug2_dopusk, krug2_vybor as kv2, krug_chestnost as kc, krug_okno as ko, krug_vybor, kub as kub_mod, tri_ispolneniya as isp
from moex_volatility.kontr.chestnyj.krug_varianty import KARTA_2

KLYUCH = {v.nomer: v.klyuch_vybora for v in KARTA_2}
COMM = isp.KOMISSII[0]


class Mir:
    """Куб-заглушка: бумаги {t: (P (K, n) int8, lr (n,))}, годы, границы годов; ячейки — настоящий `yacheyki_bloka`; исполнение e = 0 (lo = lc = 0)."""

    def __init__(self, bumagi, goda, gran):
        self.goda, self._g, self._b = list(goda), gran, bumagi
        self._c = {t: {"lr": lr, "lo": np.zeros(len(lr)), "lc": np.zeros(len(lr))} for t, (_, lr) in bumagi.items()}
        self._y = {t: kub_mod.yacheyki_bloka(np.asarray(P, np.int8), self._c[t], [gran[g] for g in goda]) for t, (P, _) in bumagi.items()}

    def bumagi(self):
        return sorted(self._b)

    def poz(self, sid, t):
        return np.asarray(self._b[t][0], np.int8)

    def yach(self, sid, t):
        return self._y[t]

    def ceny(self, t):
        return self._c[t]

    def granicy_goda(self, t, god):
        return self._g[god]


def ruchnoj_mir():
    """Окно года 2016 = строки 0, 1, 2 (4 строки года 2015 без последней). lr = 0,02; −0,01; 0,03; …; комиссия 0,004 на |Δp|.
    A: всегда +1 → net 0,016; −0,01; 0,03: сумма 0,036, просадка −0,010, Кальмар 3,6. B: +1, 0, +1 → net 0,016; −0,004; 0,026: сумма 0,038, просадка −0,004, Кальмар 9,5.
    C: +1, −1, −1 → net 0,016; 0,002; −0,03: сумма −0,012. D: нули — экспозиция 0 %."""
    lr = np.array([0.02, -0.01, 0.03, 0.01, 0.0, 0.0, 0.0, 0.0])
    P = np.array([[1] * 8, [1, 0, 1, 1, 1, 1, 1, 1], [1, -1, -1, -1, 1, 1, 1, 1], [0] * 8])
    return Mir({"X": (P, lr)}, [2015, 2016], {2015: (0, 4), 2016: (4, 8)})


def seti_ruchnye(sid):
    return [0], [0, 1], [0, 1]                  # K = 4: форма сетки нужна только видам «плато»


def vyb(nazv, kub, t="X", god=2016, e=0, bumagi=("X",)):
    with mock.patch.object(dvizhok, "seti", seti_ruchnye):
        return krug_vybor.vybor(kub, KLYUCH[nazv], "S1", t, god, e, list(bumagi))


def test_kalmar_izvestnyj_otvet_yarusy_i_rezerv():
    r = vyb("W09", ruchnoj_mir())
    assert [k for k, _ in r["top10"]] == [1, 0, 2, 3]                     # B (9,5), A (3,6), C (сумма < 0: ярус 2), D (экспозиция 0 %: ярус 3)
    assert [s for _, s in r["top10"][:2]] == pytest.approx([9.5, 3.6]) and r["rezerv"] is True


def test_naimenshaya_prosadka_izvestnyj_otvet_i_dobor():
    r = vyb("W10", ruchnoj_mir())
    assert [k for k, _ in r["top10"]] == [1, 0, 3, 2]                     # допущены A, B: B (|просадка| 0,004) раньше A (0,010); добор по Шарпу: D (0) раньше C (< 0)
    assert [s for _, s in r["top10"][:2]] == pytest.approx([0.004, 0.010]) and r["rezerv"] is True


def test_kalmar_otlichaetsya_ot_shiarpa_i_ot_summy_na_etom_primere():
    """Контроль силы примера: по сумме окна B выше A на 0,002 (0,038 против 0,036), а по Кальмару — в 2,6 раза (9,5 против 3,6); по Шарпу порядок A, B определён отдельно."""
    kub = ruchnoj_mir()
    sh = kub_sharpe(kub)
    r = vyb("W09", kub)
    assert [k for k, _ in r["top10"][:2]] == [1, 0] and r["top10"][0][1] / r["top10"][1][1] == pytest.approx(9.5 / 3.6)
    assert sh[1] != sh[0]


def kub_sharpe(kub):
    return ko.sharpe_vektor(kub, "S1", "X", 2016, ("rash",), 0, 0)


def seti_plato(sid):
    return [0, 1, 2], [0, 1], [0]               # три сигнала по две комбинации


def mir_plato():
    rng = np.random.default_rng(3)
    n = 400
    lr = rng.normal(0.001, 0.01, n)
    znak = np.sign(lr).astype(int)
    shum = znak * np.where(rng.random(n) < 0.12, -1, 1)
    P = np.array([znak, -np.ones(n, int),                                  # сигнал 0: лучшая единичная комбинация (знание будущего) и шорт
                  shum, shum,                                              # сигнал 1: две хорошие комбинации (12 % ошибок)
                  np.ones(n, int), np.ones(n, int)])                       # сигнал 2: «купил и держи»
    gran = {2015: (0, 100), 2016: (100, 200), 2017: (200, 300), 2018: (300, 400)}
    return Mir({"X": (P, lr)}, [2015, 2016, 2017, 2018], gran), P, lr


def sharpe_okna_rukami(P, lr, a0, E):
    out = []
    for p in P:
        p = p[:E].astype(float)
        net = p * lr[:E] - np.abs(p - np.concatenate([[0.0], p[:-1]])) * COMM
        net = net[a0:]
        out.append(net.mean() / net.std(ddof=1) * np.sqrt(252) if net.std(ddof=1) > 1e-12 else 0.0)
    return np.array(out)


def test_plato_vybiraet_signal_po_srednemu_a_ne_po_luchshej_kombinacii():
    kub, P, lr = mir_plato()
    sh = sharpe_okna_rukami(P, lr, 0, 299)                                 # окно 2018 = строки [0, 299)
    srednee = sh.reshape(3, 2).mean(axis=1)
    assert int(np.argmax(sh)) // 2 == 0 and int(np.argmax(srednee)) == 1   # контраст: лучшая комбинация в сигнале 0, а лучшее плато — сигнал 1
    with mock.patch.object(dvizhok, "seti", seti_plato):
        r4 = krug_vybor.vybor(kub, KLYUCH["W04"], "S1", "X", 2018, 0, ["X"])
        r5 = krug_vybor.vybor(kub, KLYUCH["W05"], "S1", "X", 2018, 0, ["X"])
    assert [k for k, _ in r4["top10"]] == [2, 3] and r4["top10"][0][1] == pytest.approx(srednee[1], abs=1e-8)       # W04: обе комбинации сигнала 1
    assert [k for k, _ in r5["top10"]] == sorted([2, 3], key=lambda k: -sh[k])                                        # W05: 10 лучших внутри сигнала 1 (их две)


def test_plato_obshchij_signal_srednij_po_bumagam():
    kub, P, lr = mir_plato()
    rng = np.random.default_rng(4)
    lr2 = rng.normal(0.001, 0.01, len(lr))
    P2 = np.array([np.sign(lr2), -np.sign(lr2), np.ones(len(lr)), np.ones(len(lr)), np.ones(len(lr)), np.ones(len(lr))]).astype(int)
    kub2 = Mir({"X": (P, lr), "Y": (P2, lr2)}, kub.goda, kub._g)
    sh = np.stack([sharpe_okna_rukami(P, lr, 0, 299), sharpe_okna_rukami(P2, lr2, 0, 299)])
    ozhid = int(np.argmax(sh.reshape(2, 3, 2).mean(axis=(0, 2))))
    with mock.patch.object(dvizhok, "seti", seti_plato):
        r = krug_vybor.vybor(kub2, KLYUCH["W06"], "S1", "X", 2018, 0, ["X", "Y"])
    assert [k for k, _ in r["top10"]] == [2 * ozhid, 2 * ozhid + 1]


def mir_szhatie():
    rng = np.random.default_rng(11)
    n, K = 400, 8
    bum = {}
    for t in "XYZ":
        lr = rng.normal(0.0008, 0.01, n)
        P = np.array([np.where(rng.random(n) < 0.6, np.sign(rng.normal(0.0, 1, n)), 0) for _ in range(K)]).astype(int)
        P[7] = 0                                                           # комбинация 7 не торгует: экспозиция 0 % (отсекается фильтром)
        bum[t] = (P, lr)
    return Mir(bum, [2015, 2016, 2017, 2018], {2015: (0, 100), 2016: (100, 200), 2017: (200, 300), 2018: (300, 400)}), bum


def test_szhatie_izvestnyj_otvet_poluschuma_rangov_i_filtr_ekspozicii():
    kub, bum = mir_szhatie()
    sh = np.stack([sharpe_okna_rukami(bum[t][0], bum[t][1], 0, 299) for t in "XYZ"])
    rang = np.argsort(np.argsort(-sh, axis=1, kind="stable"), axis=1) + 1
    sr = rang.mean(axis=0)
    rs = rang.sum(axis=0)
    for i, t in enumerate("XYZ"):
        ozh = 3 * rang[i] + rs                                             # целое: 2·3·(ранг + средний ранг)/2 — точные ничьи
        ozhid = [int(k) for k in np.lexsort((np.arange(8), np.where(np.arange(8) == 7, 10 ** 9, ozh)))]     # комбинация 7 (экспозиция 0 %) — в добор
        with mock.patch.object(dvizhok, "seti", lambda sid: ([0], list(range(8)), [0])):
            r = krug_vybor.vybor(kub, KLYUCH["W08"], "S1", t, 2018, 0, list("XYZ"))
        assert [k for k, _ in r["top10"]] == ozhid and r["rezerv"] is True          # допущено 7 < 10 — набор добран, «резерв»
        assert r["top10"][0][1] == pytest.approx(ozh[ozhid[0]] / 6)
    # контраст: порядок по оценке отличается и от порядка по собственному рангу, и от среднего ранга хотя бы у одной бумаги
    order = lambda key: [int(k) for k in np.lexsort((np.arange(8), np.where(np.arange(8) == 7, 10 ** 9, key)))]
    assert sum(order(3 * rang[i] + rs) != order(rang[i]) for i in range(3)) >= 1
    assert sum(order(3 * rang[i] + rs) != order(rs) for i in range(3)) >= 1


def test_obshchie_s_dopuskom_po_ekspozicii_uberajut_ne_torguyushchie():
    kub, bum = mir_szhatie()
    sh = np.stack([sharpe_okna_rukami(bum[t][0], bum[t][1], 0, 299) for t in "XYZ"])
    rang = np.argsort(np.argsort(-sh, axis=1, kind="stable"), axis=1) + 1
    sr = rang.mean(axis=0)
    sr_bez = np.where(np.arange(8) == 7, np.inf, sr)
    with mock.patch.object(dvizhok, "seti", lambda sid: ([0], list(range(8)), [0])):
        r = krug_vybor.vybor(kub, KLYUCH["W07"], "S1", "X", 2018, 0, list("XYZ"))
    assert [k for k, _ in r["top10"]] == [int(k) for k in np.lexsort((np.arange(8), sr_bez))]
    assert r["top10"][-1][0] == 7                                         # не торгующая комбинация — последней, в добор


def test_ekspoziciya_okna_ravna_funkcii_fiiltra_koda_na_sinteticheskom_kube(tmp_path):
    st = kc.Stend(tmp_path, 2018)
    kub = st.kuby["chistyj"]
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for okno in (("rash",), ("n", 2), ("fiks", 2016)):
            for e in range(3):
                bystro = kv2.ekspoziciya_okna(kub, "S1", "X", 2018, okno, e, blok=100)
                _, ex = ko.prosadka_i_ekspoziciya(kub, "S1", "X", 2018, okno, e, 0, np.arange(len(bystro)))
                assert np.allclose(bystro, ex, rtol=0, atol=1e-12)


KUB_REAL = Path("moex_volatility/kontr/out/kub/k6_2026-12-04")


@pytest.mark.skipif(not (KUB_REAL / "MANIFEST.json").exists(), reason="нет куба K6")
def test_ekspoziciya_okna_ravna_funkcii_fiiltra_koda_na_kube():
    from moex_volatility.kontr.chestnyj.kub_chtenie import Kub
    kub = Kub(KUB_REAL)
    ks = np.random.default_rng(1).choice(23328, 1500, replace=False)
    for e in range(3):
        bystro = kv2.ekspoziciya_okna(kub, "S2", "SBER", 2023, ("rash",), e, ks)
        _, ex = ko.prosadka_i_ekspoziciya(kub, "S2", "SBER", 2023, ("rash",), e, 0, ks)
        assert np.allclose(bystro, ex, rtol=0, atol=1e-12)


# ---- допуск бумаги
def mir_dopusk(posl=-10.0):
    """2015–2019 по 100 строк, lr = 0,001; последняя строка 2018 (её доходность берёт цену первой сессии 2019) = posl. Комбинация 0 — всегда +1, 1 — всегда −1."""
    n = 500
    lr = np.full(n, 0.001)
    lr[399] = posl
    P = np.array([np.ones(n, int), -np.ones(n, int)])
    return Mir({"X": (P, lr)}, range(2015, 2020), {y: (100 * (y - 2015), 100 * (y - 2014)) for y in range(2015, 2020)})


def test_dopusk_izvestnyj_otvet_summa_bez_poslednej_sessii_Y_minus_1():
    kub = mir_dopusk()
    v = KARTA_2[10]
    assert v.nomer == "W11" and v.dopusk
    for k, ozhid_d in ((0, 1), (1, 0)):               # длинная комбинация допущена, короткая — нет
        d, s, gody = krug2_dopusk.dopusk(kub, v, "S1", "X", 2019, 0, lambda y, k=k: {"top10": [(k, 0.0)]})
        assert gody == [2016, 2017, 2018] and d == ozhid_d


def test_dopusk_summa_tochnaya():
    kub = mir_dopusk()
    v = KARTA_2[10]
    _, s, _ = krug2_dopusk.dopusk(kub, v, "S1", "X", 2019, 0, lambda y: {"top10": [(0, 0.0)]})
    assert s == pytest.approx(0.001 * 299 - isp.KOMISSII[1], abs=1e-9)    # 299 строк по 0,001 минус вход (комиссия оценки 0,05 %: |Δp| = 1 в первой строке)


def test_mutant_dopuska_vklyuchaet_poslednyuyu_sessiyu_menyaet_otvet():
    kub = mir_dopusk()
    v = KARTA_2[10]
    with mock.patch.object(krug2_dopusk, "pravilo_dopuska", krug2_dopusk.mutanty()["dopusk_vklyuchaet_poslednyuyu_sessiyu_Y-1"]):
        d, s, _ = krug2_dopusk.dopusk(kub, v, "S1", "X", 2019, 0, lambda y: {"top10": [(0, 0.0)]})
    assert d == 0 and s < 0                                               # −10 из последней строки 2018 переворачивает знак: честный допуск был 1


def test_dopusk_ne_hvataet_treh_let_ispolzuyutsya_imeyushchiesya_i_pustoj_nabor_daet_nol():
    kub = mir_dopusk()
    v = KARTA_2[10]
    d, s, gody = krug2_dopusk.dopusk(kub, v, "S1", "X", 2017, 0, lambda y: {"top10": [(0, 0.0)]})
    assert gody == [2016] and d == 1                                      # 2014, 2015: у 2015 нет окна (первый год куба), 2014 нет в кубе
    d, s, gody = krug2_dopusk.dopusk(kub, v, "S1", "X", 2016, 0, lambda y: {"top10": [(0, 0.0)]})
    assert gody == [] and d == 0 and s == 0.0


def test_dopusk_primenyaetsya_k_pozicii_goda_i_obnulyaet_ee():
    """`primenit`: позиция года Y умножается на допуск; у короткой комбинации допуск 0 → год обнулён."""
    kub = mir_dopusk()
    v = KARTA_2[10]
    per = type("Per", (), {"bumagi": ["X"], "a": {"X": 400}})()           # период = строки 400…499 (год 2019)
    poz = {"S1": {"X": np.ones(100)}, "S2": {"X": -np.ones(100)}}
    with mock.patch.object(krug2_dopusk.krug_sborka, "GODY", (2019,)):
        out, rows = krug2_dopusk.primenit(kub, per, v, poz, lambda sid, t, y: {"top10": [(0 if sid == "S1" else 1, 0.0)]}, 0)
    assert np.all(out["S1"]["X"] == 1) and np.all(out["S2"]["X"] == 0)
    assert {(r["strategiya"], r["dopusk"]) for r in rows} == {("S1", 1), ("S2", 0)}
