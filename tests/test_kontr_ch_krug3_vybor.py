"""K9: новые виды выбора круга 3 на известном ответе: закреплённый сигнал (X01/X02), топ-50 (X06/X07), все прибыльные (X08/X09), мягкие веса (X10), редкие сделки (X12).

Ожидаемый ответ считается независимо — перебором циклами по строкам синтетического куба (Шарп окна, экспозиция, входы), не кодом выбора; позиции — вручную по строкам куба.
Окно года 2018 в синтетике — строки [0, 299): годы 2015–2017 без последней сессии 2017; год 2018 — строки [300, 400).
"""
from unittest import mock

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug3_sborka as sb, krug3_vybor as v3, krug_okno as ko, krug_sborka, krug_vybor, kub as kub_mod, tri_ispolneniya as isp
from moex_volatility.kontr.chestnyj.krug_varianty import KARTA_3, LITERATURA

KLYUCH = {v.nomer: v.klyuch_vybora for v in KARTA_3}
SBORKA = {v.nomer: v.sborka for v in KARTA_3}
COMM = isp.KOMISSII[0]
GRAN = {2015: (0, 100), 2016: (100, 200), 2017: (200, 300), 2018: (300, 400)}
E, N = 299, 400


class Mir:
    """Куб-заглушка с одной бумагой X: ячейки — настоящий `yacheyki_bloka`; исполнение e = 0 (lo = lc = 0)."""

    def __init__(self, P, lr):
        self.goda, self.P, self._c = list(GRAN), np.asarray(P, np.int8), {"lr": lr, "lo": np.zeros(len(lr)), "lc": np.zeros(len(lr))}
        self._y = kub_mod.yacheyki_bloka(self.P, self._c, [GRAN[g] for g in self.goda])

    def bumagi(self):
        return ["X"]

    def poz(self, sid, t):
        return self.P

    def yach(self, sid, t):
        return self._y

    def ceny(self, t):
        return self._c

    def granicy_goda(self, t, god):
        return GRAN[god]


def seti_k(*razmery):
    """seti с сигналами-словарями (литературный сигнал стоит вторым, если сигналов три), риск — числа, слой — числа."""
    ns, nr, ne = razmery
    sg = [{"x": i} for i in range(ns)]
    if ns == 3:
        sg[1] = LITERATURA["S1"]
    return lambda sid: (sg, list(range(nr)), list(range(ne)))


def trend(lag, dropout=0.0, znak=1, seed=0):
    """Позиции «по знаку синусоиды доходности» с запаздыванием lag дней и случайными нулями (доля dropout): положительный Шарп при znak = 1, отрицательный при −1."""
    p = znak * np.sign(np.sin(2 * np.pi * (np.arange(N) - lag) / 37 + 1e-9)).astype(int)
    p[np.random.default_rng(seed).random(N) < dropout] = 0
    return p


def lr_trend():
    return 0.0005 + 0.01 * np.sin(2 * np.pi * np.arange(N) / 37) + np.random.default_rng(5).normal(0, 0.001, N)


def nezavisimo(P, lr, e=0):
    """[(Шарп окна, экспозиция %, входы)] строк P на окне [0, 299) — циклами, как определено в KRUG_3_opredeleniya.md (e = 0)."""
    out = []
    for p in P:
        p, prev, net = [int(x) for x in p[:E]], 0, []
        for d in range(E):
            net.append(p[d] * lr[d] - abs(p[d] - prev) * COMM)
            prev = p[d]
        net = np.array(net)
        sd = net.std(ddof=1)
        sh = 0.0 if sd < 1e-12 else net.mean() / sd * np.sqrt(252)
        act = [x != 0 for x in p]
        out.append((round(sh, 9), sum(act) / E * 100, sum(1 for d in range(E) if act[d] and (d == 0 or not act[d - 1]))))
    return out


def vyb(nomer, kub, seti, god=2018, e=0):
    with mock.patch.object(dvizhok, "seti", seti):
        return krug_vybor.vybor(kub, KLYUCH[nomer], "S1", "X", god, e, ["X"])


def pozicija(nomer, kub, r):
    return sb.pozicija_goda(kub, "S1", "X", 2018, r, SBORKA[nomer])


def ruchnoj_golos(stack):
    stack = np.asarray(stack, float)
    return np.where(np.abs(stack).mean(axis=0) > 0.5, 1.0, 0.0) * np.sign(stack.sum(axis=0))


# ---- X01 / X02: сигнал закреплён, выбор только внутри его блока
def mir_signal():
    lags_a, lags_b = list(range(0, 12)), list(range(1, 13))
    lags_b = list(np.random.default_rng(2).permutation(lags_b))
    P = np.array([trend(l, 0.01 * i, seed=i) for i, l in enumerate(lags_a)] + [trend(l, 0.01 * i, seed=20 + i) for i, l in enumerate(lags_b)] + [trend(l, 0.0, -1, seed=40 + l) for l in range(12)])
    return Mir(P, lr_trend()), P


def test_X01_signal_zakreplen_deset_luchshih_vnutri_bloka_i_pozicii_usr_golos():
    kub, P = mir_signal()
    r = vyb("X01", kub, seti_k(3, 1, 12))
    sh = np.array([x[0] for x in nezavisimo(P, kub._c["lr"])])
    ozhid = sorted(range(12, 24), key=lambda k: (-sh[k], k))[:10]
    assert list(r["ks"]) == ozhid and np.allclose(r["ocenki"], sh[ozhid], atol=2e-9)
    assert max(sh[:12]) > max(sh[12:24]) and min(sh[12:24]) < 0 < max(sh[12:24])            # контраст: лучшая комбинация всей сетки в чужом блоке; в блоке есть и отрицательные
    assert set(r["ks"]) <= set(range(12, 24)) and len(r["ks"]) == 10 and r["rezerv"] is None
    assert np.array_equal(pozicija("X01", kub, r), P[ozhid][:, 300:400].astype(float).mean(axis=0))
    assert np.array_equal(pozicija("X02", kub, r), ruchnoj_golos(P[ozhid][:, 300:400]))
    assert not np.array_equal(pozicija("X01", kub, r), pozicija("X02", kub, r))               # усреднение и голосование на этом примере различаются


def test_X01_ne_beret_luchshie_chuzhogo_bloka_v_otlichie_ot_polnoj_setki():
    kub, P = mir_signal()
    seti = seti_k(3, 1, 12)
    polnaya = vyb("X06", kub, seti)
    assert polnaya["ks"][0] < 12 and set(vyb("X01", kub, seti)["ks"]).isdisjoint(range(12))              # лучшая комбинация сетки — в блоке другого сигнала


# ---- X06 / X07: топ-50 полной сетки
def mir_top50():
    P = np.array([trend(0, 0.02 * i, seed=i) for i in range(15)] + [np.zeros(N, int)] * 45)
    return Mir(P, lr_trend()), P


def test_X06_X07_top50_izvestnyj_otvet_nichi_po_men_shemu_indeksu_na_granice():
    kub, P = mir_top50()
    r = vyb("X06", kub, seti_k(6, 2, 5))
    sh = np.array([x[0] for x in nezavisimo(P, kub._c["lr"])])
    ozhid = sorted(range(60), key=lambda k: (-sh[k], k))[:50]
    assert list(r["ks"]) == ozhid and np.allclose(r["ocenki"], sh[ozhid], atol=2e-9) and r["rezerv"] is None
    assert (sh[:15] > 0).all() and (sh[15:] == 0).all()
    assert list(r["ks"][15:]) == list(range(15, 50)) and 50 not in r["ks"] and 59 not in r["ks"]          # 45 нулевых строк — равенство: берутся меньшие индексы
    assert np.array_equal(pozicija("X07", kub, r), P[ozhid][:, 300:400].astype(float).mean(axis=0))
    assert np.array_equal(pozicija("X06", kub, r), ruchnoj_golos(P[ozhid][:, 300:400]))
    assert len(r["top10"]) == 50 and r["top10"][0][0] == ozhid[0]


# ---- X08 / X09 / X10: все прибыльные; мягкие веса
def mir_pribyl(pusto=False):
    pl = [] if pusto else [trend(0, 0.02 * i, seed=i) for i in range(5)]
    P = np.array(pl + [np.zeros(N, int)] * (12 - len(pl)) + [trend(0, 0.02 * i, -1, seed=30 + i) for i in range(12)])
    return Mir(P, lr_trend()), P


def test_X08_X09_X10_vse_pribylnye_strogo_bolshe_nulya_i_pozicii():
    kub, P = mir_pribyl()
    r = vyb("X08", kub, seti_k(2, 3, 4))
    sh = np.array([x[0] for x in nezavisimo(P, kub._c["lr"])])
    ozhid = [k for k in range(24) if sh[k] > 0]
    assert ozhid == [0, 1, 2, 3, 4] and list(r["ks"]) == ozhid and np.allclose(r["ocenki"], sh[ozhid], atol=2e-9) and r["top10"] is None
    assert (sh[5:12] == 0).all() and (sh[12:] < 0).all()                                      # нулевой Шарп (нет сделок) не «прибыльный»; убыточные — тоже нет
    st = P[ozhid][:, 300:400].astype(float)
    assert np.array_equal(pozicija("X08", kub, r), ruchnoj_golos(st))
    assert np.array_equal(pozicija("X09", kub, r), st.mean(axis=0))
    w = np.maximum(sh[ozhid], 0)
    x10 = pozicija("X10", kub, r)
    assert np.allclose(x10, (w[:, None] * st).sum(axis=0) / w.sum(), atol=1e-7) and not np.allclose(x10, st.mean(axis=0), atol=1e-6)    # веса ≠ равные


def test_vse_pribylnye_pusto_pozicija_nol_dlya_vseh_sborok():
    kub, P = mir_pribyl(pusto=True)
    r = vyb("X08", kub, seti_k(2, 3, 4))
    assert len(r["ks"]) == 0
    for nomer in ("X08", "X09", "X10"):
        assert not pozicija(nomer, kub, r).any() and len(pozicija(nomer, kub, r)) == 100


def test_mjagkie_vesa_vse_vesa_nulevye_pozicija_nol_i_otricatelnyj_ves_ne_vkhodit():
    kub, P = mir_pribyl()
    assert not sb.pozicija_goda(kub, "S1", "X", 2018, {"ks": [1, 2], "ocenki": [0.0, -1.0]}, "ves").any()
    r = {"ks": [0, 1], "ocenki": [2.0, -5.0]}                                                  # отрицательный вес обнуляется: позиция = строка 0
    assert np.array_equal(sb.pozicija_goda(kub, "S1", "X", 2018, r, "ves"), P[0, 300:400].astype(float))


def test_sborka_bolshih_naborov_ravna_prezhnej_sborke_pobitovo():
    rng = np.random.default_rng(4)
    P = rng.integers(-1, 2, (30, N))
    kub = Mir(P, lr_trend())
    for ks in ([3], [0, 5, 7, 11, 29], list(range(30))):
        for rezhim in ("golos", "usr"):
            assert np.array_equal(sb.pozicija_goda(kub, "S1", "X", 2018, {"ks": ks, "ocenki": np.ones(len(ks))}, rezhim), krug_sborka.pozicii_goda(kub, "S1", "X", 2018, ks, rezhim))
    vse = {"ks": np.arange(30), "ocenki": np.ones(30)}
    for rezhim in ("golos", "usr"):                                                            # весь набор = прежняя «вся сетка»
        assert np.array_equal(sb.pozicija_goda(kub, "S1", "X", 2018, vse, rezhim, blok=7), krug_sborka.vsya_setka(kub, "S1", "X", 2018, rezhim))


# ---- X12: редкие сделки
def lr_dlinnyj():
    return 0.003 + 0.004 * np.sin(0.7 * np.arange(N)) + np.random.default_rng(7).normal(0, 0.0005, N)


def stroka_s_propuskami(j):
    """Всё время +1, кроме j−1 однодневных пропусков (дни 20, 40, …): ровно j входов в окне."""
    p = np.ones(N, int)
    for i in range(1, j):
        p[20 * i] = 0
    return p


def korotkaya(dni, s):
    p = np.zeros(N, int)
    p[s:s + dni] = 1
    return p


def mir_redkie():
    P = [stroka_s_propuskami(j) for j in range(1, 15)] + [korotkaya(20, 60), korotkaya(20, 150), korotkaya(10, 90), -np.ones(N, int), np.zeros(N, int)]
    return Mir(np.array(P), lr_dlinnyj()), np.array(P)


def test_X12_redkie_sdelki_izvestnyj_otvet_dopusk_nichya_po_sharpu():
    kub, P = mir_redkie()
    r = vyb("X12", kub, seti_k(1, 1, 19))
    h = nezavisimo(P, kub._c["lr"])
    sh, ex, vh = (np.array([x[i] for x in h]) for i in range(3))
    assert list(vh[:14]) == list(range(1, 15)) and ex[16] < 5 < ex[14] and sh[16] > 0 and sh[17] < 0 and sh[18] == 0                  # условия примера
    adm = [k for k in range(19) if sh[k] > 0 and ex[k] > 5]
    ozhid = sorted(adm, key=lambda k: (vh[k], -sh[k], k))[:10]
    assert adm == list(range(16)) and list(r["ks"]) == ozhid and r["rezerv"] is False
    assert sh[14] != sh[15] and sh[0] > sh[14] and sh[0] > sh[15] and ozhid[:3] == [0] + sorted([14, 15], key=lambda k: -sh[k])    # один вход: Шарп решает, 0 раньше коротких
    assert sorted(ozhid[3:]) == list(range(1, 8))                                                  # 2…8 входов; строки 8–13 (9…14 входов) не вошли, хотя их Шарп выше, чем у коротких
    assert max(sh[8:14]) > sh[14] and set(range(8, 14)).isdisjoint(ozhid)
    st = P[ozhid][:, 300:400].astype(float)
    assert np.array_equal(pozicija("X12", kub, r), ruchnoj_golos(st))


def test_X12_dobor_po_sharpu_kogda_dopushchennyh_menshe_desyati():
    P = np.array([stroka_s_propuskami(j) for j in range(1, 6)] + [korotkaya(10, 90), -np.ones(N, int), np.zeros(N, int), np.zeros(N, int)])
    kub = Mir(P, lr_dlinnyj())
    r = vyb("X12", kub, seti_k(1, 1, 9))
    sh = np.array([x[0] for x in nezavisimo(P, kub._c["lr"])])
    assert list(r["ks"]) == [0, 1, 2, 3, 4, 5, 7, 8, 6] and r["rezerv"] is True                        # допущены 0–4 (по входам), затем по Шарпу: 5 (>0), 7 и 8 (=0, меньший индекс), 6 (<0)
    assert sh[5] > 0 == sh[7] == sh[8] > sh[6]


def naivnye_vhody(p, e, a0, E_):
    """Входы строк [a0, E_): q[d] ≠ 0 и q[d−1] = 0; q — «позиция в день»: e=0 p[d]; e=1 p[d], а если 0 — p[d−1]; e=2 p[d−1]."""
    p, q = [int(x) for x in p[:E_]], []
    for d in range(E_):
        pred = p[d - 1] if d > 0 else 0
        q.append(p[d] if e == 0 else ((p[d] if p[d] != 0 else pred) if e == 1 else pred))
    return sum(1 for d in range(a0, E_) if q[d] != 0 and (d == 0 or q[d - 1] == 0))


@pytest.mark.parametrize("e", (0, 1, 2))
@pytest.mark.parametrize("okno", (("rash",), ("n", 1)))
def test_vhody_okna_ravny_perebor_dlya_trekh_ispolnenij_i_nenulevogo_nachala_okna(e, okno):
    rng = np.random.default_rng(11)
    P = np.array([np.where(rng.random(N) < 0.3, rng.integers(-1, 2, N), 0) for _ in range(25)] + [np.zeros(N, int)])
    kub = Mir(P, lr_trend())
    a0, E_ = ko.okno_strok(kub, "X", 2018, okno)
    assert (a0, E_) == ((0, 299) if okno == ("rash",) else (200, 299))
    got = v3.vhody_okna(kub, "S1", "X", 2018, okno, e, np.arange(26), blok=8)
    assert list(got) == [naivnye_vhody(p, e, a0, E_) for p in P] and got[-1] == 0 and got.max() > 5
