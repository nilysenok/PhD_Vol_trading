"""K7: сборка позиции (усреднение / голосование / один), критерии выбора на руками посчитанных примерах, окна, нейтральные значения, этапный поиск = код базы."""
from unittest import mock

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug_chestnost as kc, krug_okno as ko, krug_sborka as sb, krug_varianty as kv, krug_vybor as kvy
from moex_volatility.kontr.chestnyj import otbor_kuba, tri_ispolneniya as isp


class Kubik:
    """Заглушка куба: годы, позиции (K, n), ячейки (K, G, 3, 2, 9) и границы года — для примеров, посчитанных руками."""

    def __init__(self, goda, yach=None, poz=None, gran=None):
        self.goda, self._y, self._p, self._g = list(goda), yach, poz, gran

    def yach(self, sid, t):
        return self._y[t] if isinstance(self._y, dict) else self._y

    def poz(self, sid, t):
        return self._p

    def granicy_goda(self, t, god):
        return self._g[god]

    def bumagi(self):
        return ["X", "Y"]


def yacheyki(summy_goda, net_posl=None, n=250, s2=0.02):
    """Ячейки одной бумаги (K, G, 3, 2, 9): summy_goda[k] — чистая сумма по годам (e, комиссия — одинаково), поле 8 — net последней строки."""
    K, G = len(summy_goda), len(summy_goda[0])
    y = np.zeros((K, G, 3, 2, isp.NPOL))
    y[..., 0], y[..., 2] = n, s2
    y[..., 1] = np.asarray(summy_goda, float)[:, :, None, None]
    if net_posl is not None:
        y[..., 8] = np.asarray(net_posl, float)[:, :, None, None]
    return y


# ---- усреднение / голосование / один: известный ответ
STEK = np.array([[1, 0, -1, 1], [1, 1, -1, 0], [-1, 0, -1, 0]], float)


def test_usrednenie_izvestnyj_otvet():
    assert np.allclose(sb.sobrat(STEK, "usr"), [1 / 3, 1 / 3, -1, 1 / 3])


def test_golosovanie_izvestnyj_otvet():
    # средний |позиции| = [1, 1/3, 1, 1/3]: порог 0,5 пропускает 1-й и 3-й столбцы; sign(Σ) = [1, ., −1, .]
    assert list(sb.sobrat(STEK, "golos")) == [1, 0, -1, 0]


def test_odin_beret_pervuyu_stroku_ranga_1():
    assert list(sb.sobrat(STEK, "odin")) == [1, 0, -1, 1]


def test_usrednenie_ne_ravno_golosovaniyu_na_primere_mutant_podmeny_lovitsya():
    assert not np.array_equal(sb.sobrat(STEK, "usr"), sb.sobrat(STEK, "golos"))
    with mock.patch.object(sb.dvizhok, "golos", lambda st: np.sign(np.asarray(st, float).sum(axis=0))):
        assert list(sb.sobrat(STEK, "golos")) != [1, 0, -1, 0]       # голосование без порога — другой ответ


def test_sborka_beret_rangi_po_poryadku_V08_V09_V10():
    P = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1], [-1, -1, -1], [-1, -1, -1], [-1, -1, -1]] + [[0, 0, 0]] * 4, np.int8)
    kub = Kubik([2022], poz=P, gran={2022: (0, 3)})
    ks = list(range(10))                       # ранги 1…10: три плюса, три минуса, четыре нуля
    by = {v.nomer: v for v in kv.KARTA_1}
    got = {n: sb.pozicii_goda(kub, "S1", "X", 2022, ks[:by[n].top], by[n].sborka) for n in ("V08", "V09", "V10")}
    assert list(got["V08"]) == [1, 1, 1]                       # один — ранг 1
    assert np.allclose(got["V09"], (3 - 2) / 5)                # ранги 1–5: три «+1», два «−1»
    assert np.allclose(got["V10"], (3 - 3) / 10)               # ранги 1–10: 3 − 3 → 0


def test_vsya_setka_ravna_pryamomu_usredneniyu_i_golosovaniyu():
    rng = np.random.default_rng(5)
    P = rng.integers(-1, 2, (50, 30)).astype(np.int8)
    kub = Kubik([2022], poz=P, gran={2022: (4, 25)})
    assert np.allclose(sb.vsya_setka(kub, "S1", "X", 2022, "usr", blok=7), P[:, 4:25].astype(float).mean(axis=0))
    assert np.array_equal(sb.vsya_setka(kub, "S1", "X", 2022, "golos", blok=7), dvizhok.golos(P[:, 4:25].astype(float)))


# ---- окна
def test_pravilo_okna_vidy():
    kub = Kubik(range(2015, 2026))
    assert ko.pravilo_okna(kub, 2022, ("rash",)) == (2015, 2021, True)
    assert ko.pravilo_okna(kub, 2022, ("n", 2)) == (2020, 2021, True)
    assert ko.pravilo_okna(kub, 2022, ("n", 3)) == (2019, 2021, True)
    assert ko.pravilo_okna(kub, 2022, ("n", 5)) == (2017, 2021, True)
    assert ko.pravilo_okna(kub, 2017, ("n", 5)) == (2015, 2016, True)       # окно не уходит раньше первого года куба
    assert {ko.pravilo_okna(kub, g, ("fiks", 2021)) for g in (2022, 2023, 2024, 2025)} == {(2015, 2021, True)}


# ---- критерии на посчитанных руками примерах
def _top(r):
    return [k for k, _ in r["top10"]]


def test_V12_dolya_pribylnyh_let_s_isklyucheniem_poslednej_sessii():
    # годы окна 2015–2017 (Y = 2018). A: +,+,−; B: +,+,+; C: +,+,«0,001, но это net последней строки» → без неё сумма 0, год не прибыльный
    y = yacheyki([[.10, .10, -.05, 0], [.05, .05, .05, 0], [.05, .05, .001, 0]], net_posl=[[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, .001, 0]])
    kub = Kubik(range(2015, 2019), yach=y)
    r = kvy.polnaya(kub, "S1", "X", 2018, ("rash",), 0, 0, "ustojchivost", False)
    assert _top(r) == [1, 0, 2] and np.allclose([s for _, s in r["top10"]], [1, 2 / 3, 2 / 3])
    with mock.patch.object(ko, "pravilo_okna", lambda k, g, o: (2015, 2017, False)):       # мутант: последняя сессия не исключена
        assert _top(kvy.polnaya(kub, "S1", "X", 2018, ("rash",), 0, 0, "ustojchivost", False)) == [1, 2, 0]


def _obshchie_kub():
    x = yacheyki([[.03, .03, .03], [.05, -.01, .02], [.01, .01, .01]])
    y = yacheyki([[.01, .01, -.01], [.04, .03, .02], [.02, .02, .02]])
    return Kubik(range(2015, 2018), yach={"X": x, "Y": y})


def test_V13_sredniy_rang_na_rukah():
    # Шарп по бумагам убывает с суммой: X: k0 > k1 > k2; Y: k1 > k2 > k0 → средние ранги k0 = 2, k1 = 1,5, k2 = 2,5
    r = kvy.obshchie(_obshchie_kub(), "S1", ["X", "Y"], 2018, ("rash",), 0, 0, "sr_rang")
    assert _top(r) == [1, 0, 2] and np.allclose([s for _, s in r["top10"]], [1.5, 2.0, 2.5])


def test_V14_dolya_pribylnyh_kletok_nichya_po_srednemu_rangu():
    # прибыльных клеток из 6: k0 5 (X 3 + Y 2), k1 5 (X 2 + Y 3), k2 6; k0 и k1 равны — выше тот, у кого меньше средний ранг (k1)
    r = kvy.obshchie(_obshchie_kub(), "S1", ["X", "Y"], 2018, ("rash",), 0, 0, "ustojchivost")
    assert _top(r) == [2, 1, 0] and np.allclose([s for _, s in r["top10"]], [1.0, 5 / 6, 5 / 6])


def test_nichya_po_menshemu_indeksu():
    y = yacheyki([[.05, .05, .05]] * 4)                            # четыре одинаковые комбинации
    r = kvy.polnaya(Kubik(range(2015, 2019), yach=y), "S1", "X", 2018, ("rash",), 0, 0, "ustojchivost", False)
    assert _top(r) == [0, 1, 2, 3]


# ---- этапный поиск и полная сетка против прямого расчёта, нейтральные значения
@pytest.fixture(scope="module")
def kub_mini(tmp_path_factory):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        return kc.postroit(tmp_path_factory.mktemp("mini"))


@pytest.mark.parametrize("e", (0, 1, 2))
def test_etap_bazy_ravnyj_otbor_kuba(kub_mini, e):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for sid in ("S1", "S2"):
            a = kvy.vybor(kub_mini, kv.KARTA_1[0].klyuch_vybora, sid, "X", 2018, e, None)
            assert a == otbor_kuba.otbor(kub_mini, sid, "X", 2018, "chest", e, 0)


@pytest.mark.parametrize("okno", (("rash",), ("n", 2), ("n", 3)))
@pytest.mark.parametrize("e", (0, 2))
def test_polnaya_filtr_ravna_pryamomu_pereboru(kub_mini, okno, e):
    """V11 по ячейкам = перебор всех комбинаций «на лету» (фильтр Шарп > 0, просадка > −0,3, экспозиция > 5 %, резерв — 10 лучших), порядок и резерв."""
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        m = ko.OknoOkno(kub_mini, "S1", "X", 2018, okno, e, 0)
        res = [(k, *m(k)) for k in range(432)]
        ok = [r for r in res if r[1] > 0 and r[2] > -0.3 and r[3] > 5]
        pul = ok if ok else res
        ozhid = [k for k, *_ in sorted(pul, key=lambda r: r[1], reverse=True)[:10]]
        r = kvy.polnaya(kub_mini, "S1", "X", 2018, okno, e, 0, "sharpe", True)
    assert _top(r) == ozhid and r["rezerv"] == (not ok)


def test_v_sinteticheskih_dannyh_est_oba_sluchaya_filtra_i_rezerva(kub_mini):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        flagi = {kvy.polnaya(kub_mini, "S1", "X", 2018, o, 0, 0, "sharpe", True)["rezerv"] for o in (("rash",), ("n", 2), ("n", 3))}
    assert flagi == {True, False}


def test_shary_po_yacheikam_ravny_na_lotu(kub_mini):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        for okno, e, ic in ((("rash",), 0, 0), (("n", 3), 1, 1), (("fiks", 2016), 2, 0)):
            m = ko.OknoOkno(kub_mini, "S1", "X", 2018, okno, e, ic)
            sh = ko.sharpe_vektor(kub_mini, "S1", "X", 2018, okno, e, ic)
            assert np.allclose([m(k)[0] for k in range(0, 432, 5)], sh[::5], atol=2e-9)


def test_V16_odin_luchshij_signal_pri_nejtralnyh_riske_i_sloe(kub_mini):
    with mock.patch.object(dvizhok, "seti", kc.mini_seti):
        ks = kvy.nejtralnye_k("S1")
        sh = [ko.OknoOkno(kub_mini, "S1", "X", 2018, ("rash",), 0, 0)(k)[0] for k in ks]
        r = kvy.vybor(kub_mini, next(v for v in kv.KARTA_1 if v.nomer == "V16").klyuch_vybora, "S1", "X", 2018, 0, None)
    assert _top(r) == [ks[int(np.argmax(sh))]] and len(ks) == 3


def test_nejtralnye_znacheniya_na_polnoj_setke_krajnie():
    for sid in dvizhok.STRATEGII:
        sg, rg, eg = dvizhok.seti(sid)
        assert len(sg) == (27 if sid == "S1" else 9)
        assert kv.NEJTRAL_RISK["sl_mult"] == max(r["sl_mult"] for r in rg) and kv.NEJTRAL_RISK["tp_mult"] == max(r["tp_mult"] for r in rg)
        assert kv.NEJTRAL_RISK["max_hold"] == max(r["max_hold"] for r in rg) and kv.NEJTRAL_RISK["breakeven_trigger"] is None
        assert kv.NEJTRAL_RISK["cooldown_bars"] == min(r["cooldown_bars"] for r in rg) == 0 and kv.NEJTRAL_RISK["partial_exit"] is False
        assert kv.NEJTRAL_SLOJ == dict(consec_entry=min(e["consec_entry"] for e in eg), min_hold=min(e["min_hold"] for e in eg),
                                       cooldown_bars=min(e["cooldown_bars"] for e in eg), min_strength=min(e["min_strength"] for e in eg))
        i, j, ie = dvizhok.razlozhit(sid, kvy.tochka_literatury(sid))
        assert (sg[i], rg[j], eg[ie]) == (kv.LITERATURA[sid], kv.NEJTRAL_RISK, kv.NEJTRAL_SLOJ)


def test_karta_1_struktura():
    """Карточка: 18 вариантов, V08–V10 делят выбор с V01, V15/V17/V18 — без отбора, V13/V14 — общие."""
    k = {v.nomer: v for v in kv.KARTA_1}
    assert len(k) == 18 and list(k) == [f"V{i:02d}" for i in range(1, 19)]
    assert {k[n].klyuch_vybora for n in ("V01", "V08", "V09", "V10")} == {k["V01"].klyuch_vybora}
    assert {n for n, v in k.items() if v.poisk in ("tochka", "nichego")} == {"V15", "V17", "V18"}
    assert {n for n, v in k.items() if v.poisk == "obshchie"} == {"V13", "V14"}
    assert [k[n].top for n in ("V08", "V09", "V10")] == [1, 5, 10] and k["V06"].ic == 1 and not k["V07"].filtr
