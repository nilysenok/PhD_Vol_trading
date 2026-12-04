"""K6: куб на синтетике (малый срез, без сети): окна отбора, граница отложенной выборки, мутанты «комиссия 0,40 → 0,05» и «год Y+1 в ячейку Y»,
движок (причинность автомата, индексы, голосование)."""
import json

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr import dannye, pozicii_a
from moex_volatility.kontr.chestnyj import dvizhok, tri_ispolneniya as isp, kub as kub_mod
from moex_volatility.kontr.chestnyj.kub_chtenie import Kub

GODA = [2015, 2016, 2017, 2018]      # как в кубе: первый год — с бара WARMUP=200 (2015-03-26)
N_KOMB = 12


def seriya(zerno=3, portit_s=None):
    d = pd.bdate_range("2014-06-09", "2019-03-29")
    rng = np.random.default_rng(zerno)
    cl = 100 * np.exp(np.cumsum(rng.normal(0, .02, len(d))))
    op = cl * np.exp(rng.normal(0, .005, len(d)))
    if portit_s is not None:                      # все цены с даты portit_s и позже — другие
        m = d >= portit_s
        cl, op = cl.copy(), op.copy()
        cl[m] *= np.exp(rng.normal(0, .3, m.sum()))
        op[m] *= np.exp(rng.normal(0, .3, m.sum()))
    return d, op, cl


def pozicii(n, zerno=5):
    rng = np.random.default_rng(zerno)
    return np.repeat(rng.integers(-1, 2, (N_KOMB, n // 7 + 1)), 7, axis=1)[:, :n].astype(np.int8)


def postroit(tmp_path, d, op, cl, p, mutant_god=False):
    """Мини-куб одной бумаги X из позиций p (K, n); возвращает Kub. Использует те же функции, что kub.stroit_bumagu."""
    lr = np.zeros(len(cl))
    lr[:-1] = np.log(cl[1:] / cl[:-1])
    lo, lc = isp.ceny_otkrytie(op, cl)
    a = {"lr": lr, "lo": lo, "lc": lc}
    gran = dvizhok.granicy_godov(d, GODA)
    np.savez(tmp_path / "ceny_X.npz", dates=d.values.astype("datetime64[ns]").astype(np.int64), open=op, close=cl, lr=lr, lo=lo, lc=lc)
    np.save(tmp_path / "poz_S1_X.npy", p)
    np.save(tmp_path / "yach_S1_X.npy", kub_mod.yacheyki_bloka(p, a, gran))
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"goda": GODA, "warmup": 200, "bumagi_n_strok": {"X": len(cl)}}))
    return Kub(tmp_path)


def napryamuyu(d, op, cl, p, god, e, ic, variant):
    """Шарп окна отбора по позициям и ценам без куба: окно [WARMUP, E) — как strategies_walkforward_v4.py:503 и K5."""
    lr = np.zeros(len(cl))
    lr[:-1] = np.log(cl[1:] / cl[:-1])
    lo, lc = isp.ceny_otkrytie(op, cl)
    swf, _ = pozicii_a.zagruzit_kod()
    ys, ye = swf._year_bounds(d, god)[0], swf._year_bounds(d, god + 1)[0]
    E = ye if variant == "pech" else ys - 1
    net = isp.chistaya(p.astype(float), e, lr, lo, lc, isp.KOMISSII[ic])[:, 200:E]
    return np.array([np.mean(x) / np.std(x, ddof=1) * np.sqrt(252) if np.std(x, ddof=1) > 1e-12 else 0.0 for x in net])


@pytest.mark.parametrize("variant,god", (("pech", 2017), ("chest", 2017), ("chest", 2016), ("pech", 2018)))
@pytest.mark.parametrize("e", (0, 1, 2))
@pytest.mark.parametrize("ic", (0, 1))
def test_sharpe_okna_iz_yacheek_ravno_pryamomu(tmp_path, variant, god, e, ic):
    d, op, cl = seriya()
    p = pozicii(len(cl))
    k = postroit(tmp_path, d, op, cl, p)
    assert np.allclose(k.sharpe_okna("S1", "X", god, variant, e, ic), napryamuyu(d, op, cl, p, god, e, ic, variant), rtol=1e-8, atol=1e-10)


def test_mutant_komissiya_otbora_040_zamenena_na_005_lovitsya(tmp_path, monkeypatch):
    d, op, cl = seriya()
    p = pozicii(len(cl))
    monkeypatch.setattr(isp, "KOMISSII", (0.0005, 0.0005))
    k = postroit(tmp_path, d, op, cl, p)
    monkeypatch.undo()
    chisto = napryamuyu(d, op, cl, p, 2017, 0, 0, "chest")
    assert not np.allclose(k.sharpe_okna("S1", "X", 2017, "chest", 0, 0), chisto, rtol=1e-8, atol=1e-10)


def test_mutant_god_Y_plus_1_v_yacheyku_Y_lovitsya(tmp_path, monkeypatch):
    d, op, cl = seriya()
    p = pozicii(len(cl))
    orig = dvizhok.granicy_godov
    monkeypatch.setattr(dvizhok, "granicy_godov", lambda dates, goda: orig(dates, [g + 1 for g in goda]))
    k = postroit(tmp_path, d, op, cl, p)
    monkeypatch.undo()
    assert not np.allclose(k.sharpe_goda("S1", "X", 2017, 0, 0), napryamuyu_goda(d, op, cl, p, 2017, 0, 0), atol=1e-10)


def napryamuyu_goda(d, op, cl, p, god, e, ic):
    lr = np.zeros(len(cl))
    lr[:-1] = np.log(cl[1:] / cl[:-1])
    lo, lc = isp.ceny_otkrytie(op, cl)
    swf, _ = pozicii_a.zagruzit_kod()
    ys, ye = swf._year_bounds(d, god)[0], swf._year_bounds(d, god + 1)[0]
    net = isp.chistaya(p.astype(float), e, lr, lo, lc, isp.KOMISSII[ic])[:, ys:ye]
    return np.array([np.mean(x) / np.std(x, ddof=1) * np.sqrt(252) if np.std(x, ddof=1) > 1e-12 else 0.0 for x in net])


def test_sharpe_goda_iz_yacheek_ravno_pryamomu(tmp_path):
    d, op, cl = seriya()
    p = pozicii(len(cl))
    k = postroit(tmp_path, d, op, cl, p)
    for e in range(3):
        assert np.allclose(k.sharpe_goda("S1", "X", 2017, e, 1), napryamuyu_goda(d, op, cl, p, 2017, e, 1), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("e", (0, 1, 2))
def test_granica_otlozhennoj_vyborki_okno_chest_ne_zavisit_ot_cen_goda_Y(tmp_path, e):
    """Порча всех цен с первой сессии года Y: Шарп окна «до года Y» не меняется (все исполнения, обе комиссии); «как напечатано» меняется (контроль силы)."""
    god = 2017
    d, op, cl = seriya()
    p = pozicii(len(cl))
    k0 = postroit(tmp_path / "a" if (tmp_path / "a").mkdir() is None else tmp_path, d, op, cl, p)
    d2, op2, cl2 = seriya(portit_s=pd.Timestamp(f"{god}-01-01"))
    (tmp_path / "b").mkdir()
    k1 = postroit(tmp_path / "b", d2, op2, cl2, p)
    for ic in (0, 1):
        # сумма ячеек минус последняя строка: равенство с точностью округления (1e-16), порча даёт порядок 1e-1
        assert np.allclose(k0.sharpe_okna("S1", "X", god, "chest", e, ic), k1.sharpe_okna("S1", "X", god, "chest", e, ic),
                           rtol=1e-9, atol=1e-11)
        assert not np.allclose(k0.sharpe_okna("S1", "X", god, "pech", e, ic), k1.sharpe_okna("S1", "X", god, "pech", e, ic))


def test_mutant_okno_vklyuchaet_poslednyuyu_sessiyu_lovitsya(tmp_path):
    """Мутант: окно «до Y» без вычитания последней строки Y−1 (до K5) — порча цен года Y его меняет, тест порчи это видит."""
    god = 2017
    d, op, cl = seriya()
    p = pozicii(len(cl))
    k0 = postroit(tmp_path, d, op, cl, p)
    d2, op2, cl2 = seriya(portit_s=pd.Timestamp(f"{god}-01-01"))
    (tmp_path / "b").mkdir()
    k1 = postroit(tmp_path / "b", d2, op2, cl2, p)
    s = lambda k: isp.sharpe_iz_summ(*(np.asarray(k.yach("S1", "X")[:, : GODA.index(god), 0, 0, :]).sum(axis=1)[:, i] for i in (0, 1, 2)))
    assert not np.array_equal(s(k0), s(k1))


def mini_otbor(tmp_path, monkeypatch, d, op, cl, god, e, variant, sdvig_okna=0):
    """Отбор `otbor.otbor` на мини-сетке 3×6×24 со случайными позициями; sdvig_okna=1 — мутант: окно «до Y» на строку длиннее."""
    from moex_volatility.kontr.chestnyj import otbor_kuba as otbor
    sg, rg, eg = dvizhok.seti("S1")
    znak = np.where(np.arange(432) % 5 == 0, -1, 1)[:, None].astype(np.int8)
    p = pozicii(len(cl), 9)[[i % N_KOMB for i in range(3 * 6 * 24)]] * znak
    with monkeypatch.context() as m:
        m.setattr(dvizhok, "seti", lambda sid: (sg[:3], rg[:6], eg))
        k = postroit(tmp_path, d, op, cl, p)
        if sdvig_okna:
            orig = Kub.okno_strok
            m.setattr(Kub, "okno_strok", lambda self, t, g, v: (lambda a, E: (a, E + sdvig_okna))(*orig(self, t, g, v)))
        return otbor.otbor(k, "S1", "X", god, variant, e, 0)


@pytest.mark.parametrize("e", (0, 1, 2))
def test_otbor_okno_chest_ne_zavisit_ot_cen_goda_Y_a_mutant_zavisit(tmp_path, monkeypatch, e):
    """Сам отбор (фазы 1–3, голосуемый топ-10): порча цен с первой сессии года Y не меняет выбор «до года Y»; мутант с окном на строку длиннее меняет."""
    god = 2017
    d, op, cl = seriya()
    d2, op2, cl2 = seriya(portit_s=pd.Timestamp(f"{god}-01-01"))
    papki = [tmp_path / nm for nm in "abcdfg"]
    for p in papki:
        p.mkdir()
    r0 = mini_otbor(papki[0], monkeypatch, d, op, cl, god, e, "chest")
    r1 = mini_otbor(papki[1], monkeypatch, d2, op2, cl2, god, e, "chest")
    assert r0 == r1 and len(r0["top10"]) == 10
    assert mini_otbor(papki[2], monkeypatch, d, op, cl, god, e, "chest", 1) != mini_otbor(papki[3], monkeypatch, d2, op2, cl2, god, e, "chest", 1)
    assert mini_otbor(papki[4], monkeypatch, d, op, cl, god, e, "pech") != mini_otbor(papki[5], monkeypatch, d2, op2, cl2, god, e, "pech")


def test_okno_strok_do_pervoj_sessii_goda(tmp_path):
    d, op, cl = seriya()
    k = postroit(tmp_path, d, op, cl, pozicii(len(cl)))
    for g in GODA:
        a, E = k.okno_strok("X", g, "chest")
        ys = int(np.searchsorted(d, pd.Timestamp(f"{g}-01-01")))
        assert a == 200 and E == ys - 1 and d[E - 1] < pd.Timestamp(f"{g - 1}-12-31") + pd.Timedelta(days=1)


def test_obrezka_granicy_dat_dannye():
    df = pd.DataFrame({"date": pd.to_datetime(["2026-02-27", "2026-03-01", "2026-03-02", "2026-03-03"]), "x": range(4)})
    assert list(dannye.obrezat_granitsu(df)["x"]) == [0, 1]


# ---- движок
def test_indeks_i_razlozhit_vzaimno_obratny():
    for sid in dvizhok.STRATEGII:
        sg, rg, eg = dvizhok.seti(sid)
        for k in (0, 1, 23, 24, len(sg) * len(rg) * len(eg) - 1, 12345 % (len(sg) * len(rg) * len(eg))):
            i, j, ie = dvizhok.razlozhit(sid, k)
            assert dvizhok.indeks(sid, sg[i], rg[j], eg[ie]) == k


def test_golos_ruchnoj():
    st = np.array([[1, 1, 0, -1, 0], [1, 0, 0, -1, 1], [0, 0, 0, -1, 1]], float)
    # средний |pos| > 0,5 нужен для позиции; знак — sign(Σ)
    assert list(dvizhok.golos(st)) == [1, 0, 0, -1, 1]


def test_avtomat_prichinnyj_pozicii_do_end_idx_ne_zavisyat_ot_end_idx():
    swf, v4 = pozicii_a.zagruzit_kod()
    d, op, cl = seriya()
    ceny = pd.DataFrame({"ticker": "X", "date": d, "open": op, "high": np.maximum(op, cl) * 1.004, "low": np.minimum(op, cl) * 0.996,
                         "close": cl, "volume": 1e6})
    a = dvizhok.massivy("X", ceny)
    sg, rg, eg = dvizhok.seti("S1")
    sig, ex, st = dvizhok._sig("S1", a, sg[4])
    for rm in rg[:6]:
        pol = dvizhok._raw("S1", a, sig, ex, rm)
        for end in (700, 1100):
            usech = v4.dispatch_bt_atr_v3("S1", sig, ex, a["close"], a["high"], a["low"], a["ind"], rm, v4.WARMUP, end, 0)[0]
            assert np.array_equal(pol[:end], usech[:end]) and not usech[end:].any()


def test_polnaya_setka_ravna_odnoj_komb_po_indeksu(monkeypatch):
    d, op, cl = seriya()
    ceny = pd.DataFrame({"ticker": "X", "date": d, "open": op, "high": np.maximum(op, cl) * 1.004, "low": np.minimum(op, cl) * 0.996,
                         "close": cl, "volume": 1e6})
    a = dvizhok.massivy("X", ceny)
    sg, rg, eg = dvizhok.seti("S1")
    monkeypatch.setattr(dvizhok, "seti", lambda sid: (sg[:2], rg[:3], eg[:5]))
    poz = dvizhok.polnaya_setka("S1", a)
    assert poz.shape == (2 * 3 * 5, len(cl)) and poz.dtype == np.int8
    for k in range(poz.shape[0]):
        i, j, ie = dvizhok.razlozhit("S1", k)
        assert np.array_equal(poz[k], dvizhok.pozicija_odnoj("S1", a, sg[i], rg[j], eg[ie]))
