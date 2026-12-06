"""K21: новые базы `vhod.baza` (`ostatok_beta`, `otnositelno_gruppy`, `dohodnost`, `dohodnost_otn`) и условие `dop.cena_z` — известные ответы (ручной счёт циклами и
numpy отдельно от кода), сигналы S1/S2 на этих x, пары «обе стороны», мутанты, ошибки загрузки. Контракт — `KARTOCHKA_8.md`, «Определения новых полей».
Честность и ворота — `test_kontr_pr_k21_chestnost.py`, `_vorota.py`; хэши — `_hesh.py`. Настоящих данных нет, сети нет."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import novye_bazy, signaly, variant
from test_kontr_pr_k16_baza import kadry

VYH = {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 5}
NET = {"srednyaya": {"tip": "net"}, "max_bar": 3}


def ryad_cen(seed, n, sigma=0.01, start=100.0):
    return start * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, sigma, n)))


def ist_iz(bary, indeks=None):
    n = len(next(iter(bary.values())))
    ind = kadry(ryad_cen(99, n, 0.008, 1000.0)) if indeks is None else indeks
    return signaly.Istochnik(lambda tf: bary, lambda tf: ind)


def pr(baza, sid="S1", okno=10, porog=1.0, vyhod=VYH, vhod=None, **kw):
    s = {"vhod": {"okno": okno, "porog": porog, "baza": baza, **(vhod or {})}, "vyhod": vyhod, **kw}
    return getattr(variant.iz_slovarya({"id": "t", "S1": s, "S2": s}), sid)


def z_ruchnoj(x, w):
    """z = (x_t − среднее окна) / σ(ddof=1, пол 1e-12), циклами; NaN, если в окне есть NaN или окно не набрано."""
    z = np.full(len(x), np.nan)
    for t in range(w - 1, len(x)):
        a = x[t - w + 1:t + 1]
        if not np.isnan(a).any():
            z[t] = (x[t] - a.mean()) / max(a.std(ddof=1), 1e-12)
    return z


def dohod(c):
    r = np.full(len(c), np.nan)
    r[1:] = np.diff(np.log(c))
    return r


def x_beta_ruchnoj(c, ci, w):
    """Остаток по бете циклами: β_t — polyfit r на r_инд по барам t−w…t−1; e_t = r_t − β_t·r_инд_t; x = накопленная сумма e."""
    r, ri = dohod(c), dohod(ci)
    e = np.full(len(c), np.nan)
    for t in range(w + 1, len(c)):
        b = np.polyfit(ri[t - w:t], r[t - w:t], 1)[0]
        e[t] = r[t] - b * ri[t]
    x = np.full(len(c), np.nan)
    ok = ~np.isnan(e)
    x[ok] = np.cumsum(e[ok])
    return x


# --- G1: ostatok_beta ----------------------------------------------------------------------------------------------------------------

def mir_beta(n=160):
    c, ci = ryad_cen(1, n, 0.012), ryad_cen(2, n, 0.009, 1000.0)
    ci_df = kadry(ci)
    return ist_iz({"A": kadry(c)}, ci_df), c, ci


def test_beta_znanyj_otvet_x_z_i_signaly():
    ist, c, ci = mir_beta()
    w = 60
    p = pr("ostatok_beta", vhod={"beta_okno": w})
    ozh = x_beta_ruchnoj(c, ci, w)
    x = novye_bazy.x_baza(ist, ist.ryad("1d", "osnovnaya", "A"), "A", p)
    assert np.isnan(x[:w + 1]).all() and np.isfinite(x[w + 1:]).all()                  # β первого бара t = w+1: бары r_1…r_w
    assert np.allclose(x, ozh, rtol=1e-9, atol=1e-12, equal_nan=True)
    n = signaly.gotovit(ist, "A", "S1", p)
    zr = z_ruchnoj(ozh, 10)
    assert np.allclose(n.zz, zr, rtol=1e-9, atol=1e-9, equal_nan=True)
    assert np.array_equal(n.sig, np.where(zr < -1.0, 1, np.where(zr > 1.0, -1, 0)).astype(np.int8)) and (n.sig != 0).sum() > 10
    s2 = signaly.gotovit(ist, "A", "S2", pr("ostatok_beta", "S2", vhod={"beta_okno": w}))
    m = np.array([np.nan] * 9 + [ozh[t - 9:t + 1].mean() for t in range(9, len(ozh))])
    sd = np.array([np.nan] * 9 + [max(ozh[t - 9:t + 1].std(ddof=1), 1e-12) for t in range(9, len(ozh))])
    with np.errstate(invalid="ignore"):
        ozh2 = np.where(ozh <= m - sd, 1, np.where(ozh >= m + sd, -1, 0))
    assert np.array_equal(s2.sig, ozh2.astype(np.int8)) and (s2.sig != 0).any()


def test_beta_tochnyj_ostatok_posle_sdviga_i_beta_ne_vidit_bar_t():
    """r = 2·r_инд на всех барах, кроме T: там +0,05. β по барам до T равна 2 (идеальная подгонка), e_T = 0,05; в β бара T шок бара T не входит."""
    n, T, w = 120, 100, 60
    ci = ryad_cen(4, n, 0.01, 1000.0)
    ri = dohod(ci)
    r = 2 * ri
    r[T] += 0.05
    r[0] = 0.0
    c = 100.0 * np.exp(np.cumsum(r))
    ist = ist_iz({"A": kadry(c)}, kadry(ci))
    x = novye_bazy.x_baza(ist, ist.ryad("1d", "osnovnaya", "A"), "A", pr("ostatok_beta", vhod={"beta_okno": w}))
    assert x[T - 1] == pytest.approx(0.0, abs=1e-9) and x[T] == pytest.approx(0.05, abs=1e-9)
    assert x[T + 1] == pytest.approx(0.05, abs=1e-2)                                      # после шока β оценивается с бара T, x копится дальше


def _beta_v_x_ravno_ruchnomu():
    ist, c, ci = mir_beta()
    p = pr("ostatok_beta", vhod={"beta_okno": 60})
    x = novye_bazy.x_baza(ist, ist.ryad("1d", "osnovnaya", "A"), "A", p)
    return np.allclose(x, x_beta_ruchnoj(c, ci, 60), rtol=1e-9, atol=1e-12, equal_nan=True)


def test_beta_mutant_beta_vklyuchaet_bar_t_pojman(monkeypatch):
    assert _beta_v_x_ravno_ruchnomu()
    ish = novye_bazy.beta

    def mutant(r, ri, w):
        return np.r_[ish(r, ri, w)[1:], np.nan]                                       # β по барам t−w+1…t (сдвиг на бар назад не сделан)
    monkeypatch.setattr(novye_bazy, "beta", mutant)
    assert not _beta_v_x_ravno_ruchnomu()


def test_beta_net_bara_indeksa_net_x_na_nem():
    ist0, c, ci = mir_beta()
    ind = kadry(ci).drop(index=120).reset_index(drop=True)
    ist = ist_iz({"A": kadry(c)}, ind)
    x = novye_bazy.x_baza(ist, ist.ryad("1d", "osnovnaya", "A"), "A", pr("ostatok_beta", vhod={"beta_okno": 60}))
    # нет r_инд баров 120 и 121 (у 121 нет предыдущего бара индекса); β с дырой в окне (бары 121…181) не определена: до конца ряда x нет
    assert np.isnan(x[120:]).all() and np.isfinite(x[61:120]).all()


# --- G2: otnositelno_gruppy ----------------------------------------------------------------------------------------------------------

@pytest.fixture
def papka(tmp_path, monkeypatch):
    (tmp_path / "tg.csv").write_text("ticker,gruppa\nA,g1\nB,g1\nC,g1\nD,g2\nE,g3\nF,g3\n", encoding="utf-8")
    monkeypatch.setattr(novye_bazy, "PAPKA", tmp_path)
    return tmp_path


def bary_abc(n=130):
    return {t: kadry(ryad_cen(10 + i, n, 0.012)) for i, t in enumerate("ABCDEF")}


def x_gruppy_ruchnoj(bary, tiker, sosedi):
    """d_t = r_t − среднее r_t соседей, у которых бар t есть (доходность — по предыдущему бару самого соседа); x = накопленная сумма d."""
    def r_po_dnyam(df):
        return pd.Series(np.r_[np.nan, np.diff(np.log(df["close"].values))], index=pd.DatetimeIndex(df["datetime"]))
    sam = r_po_dnyam(bary[tiker])
    d = np.full(len(sam), np.nan)
    for i, dt in enumerate(sam.index):
        v = [r_po_dnyam(bary[s]).get(dt, np.nan) for s in sosedi]
        v = [q for q in v if not np.isnan(q)]
        if v and not np.isnan(sam.iloc[i]):
            d[i] = sam.iloc[i] - sum(v) / len(v)
    x = np.full(len(d), np.nan)
    ok = ~np.isnan(d)
    x[ok] = np.cumsum(d[ok])
    return x


def _gruppa_ravna_ruchnoj(bary):
    ist = ist_iz(bary)
    x = novye_bazy.x_baza(ist, ist.ryad("1d", "osnovnaya", "A"), "A", pr("otnositelno_gruppy", vhod={"gruppy": "tg"}))
    return np.allclose(x, x_gruppy_ruchnoj(bary, "A", ["B", "C"]), rtol=1e-9, atol=1e-12, equal_nan=True)


def test_gruppy_znanyj_otvet_sosed_bez_sebya_i_signaly(papka):
    bary = bary_abc()
    ist = ist_iz(bary)
    p = pr("otnositelno_gruppy", vhod={"gruppy": "tg"})
    ozh = x_gruppy_ruchnoj(bary, "A", ["B", "C"])
    x = novye_bazy.x_baza(ist, ist.ryad("1d", "osnovnaya", "A"), "A", p)
    assert np.isnan(x[0]) and np.allclose(x, ozh, rtol=1e-9, atol=1e-12, equal_nan=True)
    n = signaly.gotovit(ist, "A", "S1", p)
    zr = z_ruchnoj(ozh, 10)
    assert np.array_equal(n.sig, np.where(zr < -1.0, 1, np.where(zr > 1.0, -1, 0)).astype(np.int8)) and (n.sig != 0).sum() > 10
    assert novye_bazy.sosedi("tg", "A") == ["B", "C"] and novye_bazy.sosedi("tg", "Z") == []


def test_gruppy_u_soseda_net_bara_sredneye_po_ostavshimsya(papka):
    bary = bary_abc()
    bary["B"] = bary["B"].drop(index=[50, 51]).reset_index(drop=True)
    ist = ist_iz(bary)
    x = novye_bazy.x_baza(ist, ist.ryad("1d", "osnovnaya", "A"), "A", pr("otnositelno_gruppy", vhod={"gruppy": "tg"}))
    assert np.allclose(x, x_gruppy_ruchnoj(bary, "A", ["B", "C"]), rtol=1e-9, atol=1e-12, equal_nan=True) and np.isfinite(x[50])
    d49 = x[50] - x[49]                                                               # на баре 50 в среднем один C: d = r_A − r_C
    rA, rC = np.log(bary["A"]["close"].values[50] / bary["A"]["close"].values[49]), np.log(bary["C"]["close"].values[50] / bary["C"]["close"].values[49])
    assert d49 == pytest.approx(rA - rC)


def test_gruppy_net_soseda_i_net_gruppy_net_signala(papka):
    ist = ist_iz(bary_abc())
    for t in ("D", "Z"):                                                              # D — единственный в группе; Z — нет в файле (есть бары)
        if t == "Z":
            ist = ist_iz({**bary_abc(), "Z": kadry(ryad_cen(77, 130, 0.01))})
        n = signaly.gotovit(ist, t, "S1", pr("otnositelno_gruppy", vhod={"gruppy": "tg"}))
        assert not n.sig.any() and np.isnan(n.zz).all() and not n.vyh.any()


def test_gruppy_mutant_sama_bumaga_v_srednem_pojman(monkeypatch, papka):
    bary = bary_abc()
    assert _gruppa_ravna_ruchnoj(bary)
    g = novye_bazy.gruppirovka("tg")
    monkeypatch.setattr(novye_bazy, "sosedi", lambda imya, t: [q for q, gr in g.items() if gr == g[t]])        # мутант: группа целиком, с самой бумагой
    assert not _gruppa_ravna_ruchnoj(bary)


def test_fajly_otrasli_i_pary_ravny_kartochke():
    """Состав — буква в букву по `KARTOCHKA_8.md`; 17 бумаг у `otrasli` (все), 8 у `pary`."""
    o = {}
    for t, g in novye_bazy.gruppirovka("otrasli").items():
        o.setdefault(g, set()).add(t)
    assert sorted(map(sorted, o.values())) == sorted(map(sorted, [{"LKOH", "NVTK", "TATN"}, {"SBER", "VTBR", "MOEX"}, {"HYDR", "IRAO", "OGKB"},
                                                                 {"ALRS", "MTLR", "PHOR"}, {"MTSS", "RTKM"}, {"MGNT", "AFLT", "LSRG"}]))
    assert set(novye_bazy.gruppirovka("otrasli")) == set(variant.BUMAGI) and len(novye_bazy.gruppirovka("pary")) == 8
    pr_ = {}
    for t, g in novye_bazy.gruppirovka("pary").items():
        pr_.setdefault(g, set()).add(t)
    assert sorted(map(sorted, pr_.values())) == sorted(map(sorted, [{"LKOH", "TATN"}, {"SBER", "VTBR"}, {"HYDR", "IRAO"}, {"MTSS", "RTKM"}]))


def test_pary_obe_storony_dlinnaya_po_otstavshej_korotkaya_po_operezhavshej():
    ist = S.istochnik_1d(n=500, seed=3)
    p = pr("otnositelno_gruppy", okno=20, porog=1.0, vhod={"gruppy": "pary"})
    a, b = (signaly.gotovit(ist, t, "S1", p) for t in ("LKOH", "TATN"))
    za, zb = a.zz, b.zz
    ok = ~np.isnan(za) & (np.abs(np.abs(za) - 1.0) > 1e-9)
    assert np.allclose(za[~np.isnan(za)], -zb[~np.isnan(zb)], atol=1e-9)             # x одной бумаги = −x другой
    assert np.array_equal(a.sig[ok], -b.sig[ok]) and ((a.sig == 1) & (b.sig == -1)).sum() > 5 and ((a.sig == -1) & (b.sig == 1)).sum() > 5
    for t in ("MGNT", "NVTK", "OGKB"):                                                # бумаги без пары сигнала не имеют
        n = signaly.gotovit(ist, t, "S1", p)
        assert not n.sig.any() and np.isnan(n.zz).all()
    dl = signaly.gotovit(ist, "LKOH", "S1", pr("otnositelno_gruppy", okno=20, vhod={"gruppy": "pary"}, napravleniya="dlinnye"))
    assert not (dl.sig == -1).any() and (dl.sig == 1).any()


# --- G3: dohodnost, dohodnost_otn ----------------------------------------------------------------------------------------------------

def mir_padenie(n=140, bar=100, padenie=-0.08):
    r = np.random.default_rng(5).normal(0, 0.008, n)
    r[0], r[bar] = 0.0, padenie
    return 100.0 * np.exp(np.cumsum(r)), ryad_cen(6, n, 0.007, 1000.0)


def test_dohodnost_znanyj_otvet_vhod_posle_padeniya_i_net_vyhoda_k_srednej():
    c, ci = mir_padenie()
    ist = ist_iz({"A": kadry(c)}, kadry(ci))
    p = pr("dohodnost", okno=20, porog=2.5, vyhod=NET)
    n = signaly.gotovit(ist, "A", "S1", p)
    r = dohod(c)
    zr = z_ruchnoj(r, 20)
    assert np.allclose(n.zz, zr, rtol=1e-9, atol=1e-9, equal_nan=True)
    assert zr[100] < -2.5 and n.sig[100] == 1 and np.array_equal(n.sig, np.where(zr < -2.5, 1, np.where(zr > 2.5, -1, 0)).astype(np.int8))
    assert not n.vyh.any()                                                            # выход только по времени (max_bar)
    s2 = signaly.gotovit(ist, "A", "S2", pr("dohodnost", "S2", okno=20, porog=2.5, vyhod=NET))
    m = np.array([np.nan] * 19 + [r[t - 19:t + 1].mean() for t in range(19, len(r))])
    sd = np.array([np.nan] * 19 + [r[t - 19:t + 1].std(ddof=1) for t in range(19, len(r))])
    with np.errstate(invalid="ignore"):
        ozh = np.where(r <= m - 2.5 * sd, 1, np.where(r >= m + 2.5 * sd, -1, 0))
    assert np.array_equal(s2.sig, ozh.astype(np.int8)) and s2.sig[100] == 1


def test_dohodnost_otn_znanyj_otvet_i_krome_rynka_padenie_ne_signal():
    c, ci = mir_padenie()
    ist = ist_iz({"A": kadry(c)}, kadry(ci))
    p = pr("dohodnost_otn", okno=20, porog=2.5, vyhod=NET)
    n = signaly.gotovit(ist, "A", "S1", p)
    x = dohod(c) - dohod(ci)
    assert np.allclose(n.zz, z_ruchnoj(x, 20), rtol=1e-9, atol=1e-9, equal_nan=True) and n.sig[100] == 1
    ci2 = ci.copy()
    ci2[100:] *= np.exp(-0.08)                                                       # индекс упал так же в тот день: остаток ≈ шум, входа нет
    ist2 = ist_iz({"A": kadry(c)}, kadry(ci2))
    assert signaly.gotovit(ist2, "A", "S1", p).sig[100] == 0
    assert signaly.gotovit(ist, "A", "S1", pr("dohodnost", okno=20, porog=2.5, vyhod=NET)).sig[100] == 1


def test_dohodnost_mutant_dohodnost_bara_t_plus_1_pojman(monkeypatch):
    c, ci = mir_padenie()
    ist = ist_iz({"A": kadry(c)}, kadry(ci))

    def zz():
        return np.allclose(signaly.gotovit(ist, "A", "S1", pr("dohodnost", okno=20, porog=2.5, vyhod=NET)).zz, z_ruchnoj(dohod(c), 20), atol=1e-9, equal_nan=True)
    assert zz()
    ish = novye_bazy.dohodnosti
    monkeypatch.setattr(novye_bazy, "dohodnosti", lambda q: np.r_[ish(q)[1:], np.nan])      # в сигнале бара t — доходность бара t+1
    assert not zz()


@pytest.mark.parametrize("tip", ["z", "peresechenie", "doliya"])
@pytest.mark.parametrize("baza", ["dohodnost", "dohodnost_otn"])
def test_dohodnost_vyhod_k_srednej_zapreshchen(baza, tip):
    s = {"vhod": {"baza": baza}, "vyhod": {"srednyaya": {"tip": tip}, "max_bar": 3}}
    with pytest.raises(variant.VariantOshibka, match="к средней"):
        variant.iz_slovarya({"id": "t", "S1": s, "S2": s})
    ok = {"vhod": {"baza": baza}, "vyhod": NET}
    assert variant.iz_slovarya({"id": "t", "S1": ok, "S2": ok}).S1.vhod.baza == baza


# --- G4: dop.cena_z ------------------------------------------------------------------------------------------------------------------

def _cena_z_chast(cz_okno=20, cz_porog=1.0):
    ist = S.istochnik_1d(n=420, seed=5)
    kw = dict(okno=8, porog=0.7, vyhod=VYH)
    n0 = signaly.gotovit(ist, "AFLT", "S1", pr("otnositelno_indeksa", **kw))
    n1 = signaly.gotovit(ist, "AFLT", "S1", pr("otnositelno_indeksa", dop={"cena_z": {"okno": cz_okno, "porog": cz_porog}}, **kw))
    c = ist.ryad("1d", "osnovnaya", "AFLT").c
    zc = np.full(len(c), np.nan)
    for t in range(cz_okno - 1, len(c)):
        a = c[t - cz_okno + 1:t + 1]
        zc[t] = (c[t] - a.mean()) / max(a.std(ddof=1), 1e-12)
    with np.errstate(invalid="ignore"):
        ozh = np.where((n0.sig == 1) & (zc < -cz_porog), 1, np.where((n0.sig == -1) & (zc > cz_porog), -1, 0)).astype(np.int8)
    return n0, n1, ozh


def test_cena_z_dopolnitelnoe_uslovie_znanyj_otvet():
    n0, n1, ozh = _cena_z_chast()
    assert (n0.sig != 0).sum() > 30 and 0 < (ozh != 0).sum() < (n0.sig != 0).sum()      # условие что-то отсекает, но не всё
    assert np.array_equal(n1.sig, ozh)
    assert np.array_equal(n1.zz, n0.zz, equal_nan=True)                             # сам z (и сила) — по x базы, не по цене
    n0b, n1b, ozhb = _cena_z_chast(10, 2.0)
    assert np.array_equal(n1b.sig, ozhb) and (n1b.sig != 0).sum() < (n1.sig != 0).sum()
    with pytest.raises(variant.VariantOshibka):
        pr("cena", dop={"cena_z": {"okno": 20}})


def test_cena_z_mutant_ne_primenyaetsya_pojman(monkeypatch):
    n0, n1, ozh = _cena_z_chast()
    assert np.array_equal(n1.sig, ozh) and not np.array_equal(n0.sig, ozh)
    ish = signaly._fil_dop

    def mutant(sg, p, cl, cs):
        from dataclasses import replace
        return ish(sg, replace(p, dop=replace(p.dop, cena_z=None)), cl, cs)
    monkeypatch.setattr(signaly, "_fil_dop", mutant)
    _, n2, _ = _cena_z_chast()
    assert not np.array_equal(n2.sig, ozh)


def test_cena_z_vmeste_s_novoj_bazoj_i_n_sil():
    ist = S.istochnik_1d(n=420, seed=5)
    p = pr("ostatok_beta", okno=8, porog=0.7, dop={"cena_z": {"okno": 20, "porog": 0.5}}, otbor={"n_sil": 2, "sila": "z"})
    n = signaly.gotovit(ist, "AFLT", "S1", p)
    assert (n.sig != 0).any() and np.allclose(n.sila[n.sig != 0], np.abs(n.zz[n.sig != 0]))   # сила для отбора N — |z| новой базы


# --- ошибки загрузки ----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("vhod,dop", [
    ({"baza": "otnositelno_gruppy", "gruppy": "net_takoj"}, {}),                       # неизвестная группировка
    ({"baza": "otnositelno_gruppy", "gruppy": "../x"}, {}),                             # путь вместо имени
    ({"baza": "otnositelno_gruppy"}, {}),                                               # имя не задано
    ({"baza": "cena", "gruppy": "otrasli"}, {}),                                        # имя при чужой базе
    ({"baza": "ostatok_beta", "beta_okno": 59}, {}), ({"baza": "ostatok_beta", "beta_okno": 501}, {}),
    ({"baza": "ostatok_beta", "beta_okno": 100.5}, {}), ({"baza": "cena", "beta_okno": 100}, {}),
    ({"baza": "cena"}, {"cena_z": {"okno": 1, "porog": 1.0}}), ({"baza": "cena"}, {"cena_z": {"okno": 20, "porog": 0.0}}),
    ({"baza": "cena"}, {"cena_z": {"okno": 20, "porog": 7.0}}), ({"baza": "cena"}, {"cena_z": {"okno": 20, "porog": 1.0, "x": 1}}),
    ({"baza": "nova"}, {}),
])
def test_oshibki_zagruzki(vhod, dop):
    s = {"vhod": vhod, "dop": dop, "vyhod": VYH}
    with pytest.raises(variant.VariantOshibka):
        variant.iz_slovarya({"id": "t", "S1": s, "S2": s})


def test_dopustimye_znacheniya_k21_zagruzhayutsya():
    for vhod in ({"baza": "ostatok_beta", "beta_okno": 60}, {"baza": "ostatok_beta", "beta_okno": 500}, {"baza": "otnositelno_gruppy", "gruppy": "otrasli"},
                 {"baza": "otnositelno_gruppy", "gruppy": "pary"}):
        s = {"vhod": vhod, "vyhod": VYH, "dop": {"cena_z": {"okno": 20, "porog": 1.0}}}
        assert variant.iz_slovarya({"id": "t", "S1": s, "S2": s}).S1.dop.cena_z.okno == 20
