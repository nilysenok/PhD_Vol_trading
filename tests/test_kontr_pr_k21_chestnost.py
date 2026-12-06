"""K21, честность новых полей: порча баров ПОСЛЕ момента TC (бумаги, индекса, соседей группы) не меняет решения (sig, выход «к средней», z) баров входа не позже TC.
Два слоя: (а) 1d/1d на синтетике — порча после бара k; (б) внутридневной вход (1d/1h, 1d/10m, 4h/10m, 1h/10m) на 10-минутках. Контроль значимости: порча
что-то меняет после TC, а до TC есть сигналы. Мутанты: «сосед дня D виден внутри дня D при внутридневном входе», «доходность бара t+1 в сигнале бара t»."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import novye_bazy, signaly
from test_kontr_pr_k21_baza import NET, VYH, kadry, pr, ryad_cen

BAZY = {                                # имя случая: (baza, vhod-добавка, dop, кто портится: own | index | sosed, выход)
    "beta_own": ("ostatok_beta", {"beta_okno": 60}, None, "own", VYH),
    "beta_index": ("ostatok_beta", {"beta_okno": 60}, None, "index", VYH),
    "gruppy_own": ("otnositelno_gruppy", {"gruppy": "tgA"}, None, "own", VYH),
    "gruppy_sosed": ("otnositelno_gruppy", {"gruppy": "tgA"}, None, "sosed", VYH),
    "dohodnost_own": ("dohodnost", {}, None, "own", NET),
    "dohodnost_otn_own": ("dohodnost_otn", {}, None, "own", NET),
    "dohodnost_otn_index": ("dohodnost_otn", {}, None, "index", NET),
    "cena_z_own": ("otnositelno_indeksa", {}, {"cena_z": {"okno": 5, "porog": 0.3}}, "own", VYH),
}


@pytest.fixture
def papka(tmp_path, monkeypatch):
    (tmp_path / "tgA.csv").write_text("ticker,gruppa\nA,g\nB,g\nC,g\nAFLT,h\nSBER,h\n", encoding="utf-8")
    monkeypatch.setattr(novye_bazy, "PAPKA", tmp_path)


def sravnit(a, b, m):
    """Решения баров маски m совпадают: sig, выход, z."""
    return (np.array_equal(a.sig[m], b.sig[m]) and np.array_equal(a.vyh[m], b.vyh[m])
            and np.allclose(a.zz[m], b.zz[m], equal_nan=True, rtol=0, atol=1e-12))


def pochemu(a, b, m):
    return "до TC решения совпали" if sravnit(a, b, m) else "до TC решения изменились"


# --- (а) 1d / 1d ---------------------------------------------------------------------------------------------------------------------

K = 300


def portit(c, k=K, seed=3):
    c = c.copy()
    c[k + 1:] *= np.exp(0.3 * np.random.default_rng(seed).standard_normal(len(c) - k - 1))
    return c


def nabory_1d(sluchaj, portit_li, sid="S1"):
    baza, vh, dop, kogo, vyh = BAZY[sluchaj]
    n = 420
    cs = {t: ryad_cen(10 + i, n, 0.012) for i, t in enumerate("ABC")}
    ci = ryad_cen(99, n, 0.008, 1000.0)
    if portit_li:
        if kogo == "own":
            cs["A"] = portit(cs["A"])
        elif kogo == "sosed":
            cs["B"], cs["C"] = portit(cs["B"], seed=4), portit(cs["C"], seed=5)
        else:
            ci = portit(ci)
    ist = signaly.Istochnik(lambda tf: {t: kadry(c) for t, c in cs.items()}, lambda tf: kadry(ci))
    vh = {**vh, "gruppy": "tgA"} if baza == "otnositelno_gruppy" else vh
    kw = {"dop": dop} if dop else {}
    return signaly.gotovit(ist, "A", sid, pr(baza, sid, okno=6, porog=0.7, vyhod=vyh, vhod=vh, **kw))


@pytest.mark.parametrize("sid", ["S1", "S2"])
@pytest.mark.parametrize("sluchaj", sorted(BAZY))
def test_chestnost_1d_porcha_posle_bara_k_ne_menyaet_resheniya_do_k(papka, sluchaj, sid):
    chistyj, isporch = nabory_1d(sluchaj, False, sid), nabory_1d(sluchaj, True, sid)
    m = np.arange(len(chistyj.sig)) <= K
    assert chistyj.sig[m].any() or sid == "S2"                                       # содержательность: до k есть сигналы (S2 — допускается редкий)
    assert not np.array_equal(chistyj.sig[~m], isporch.sig[~m]) or not np.allclose(chistyj.zz[~m], isporch.zz[~m], equal_nan=True)   # порча значима
    assert sravnit(chistyj, isporch, m)


def test_chestnost_1d_mutant_dohodnost_bara_t_plus_1_pojman(papka, monkeypatch):
    m = np.arange(420) <= K
    assert sravnit(nabory_1d("dohodnost_own", False), nabory_1d("dohodnost_own", True), m)
    ish = novye_bazy.dohodnosti
    monkeypatch.setattr(novye_bazy, "dohodnosti", lambda q: np.r_[ish(q)[1:], np.nan])
    assert not sravnit(nabory_1d("dohodnost_own", False), nabory_1d("dohodnost_own", True), m)


# --- (б) внутридневной вход ----------------------------------------------------------------------------------------------------------

DNEJ = 90
TC = pd.bdate_range("2019-03-04", periods=DNEJ)[75] + pd.Timedelta(hours=13, minutes=20)


def portit_10m(b10, kogo, seed=3):
    rng = np.random.default_rng(seed)
    out = {}
    for t, df in b10.items():
        d = df.copy()
        if t in kogo:
            m = (d["datetime"] > TC).values
            f = np.exp(0.3 * rng.standard_normal(m.sum()))
            for c in ("open", "high", "low", "close"):
                d.loc[m, c] = d.loc[m, c].values * f
        out[t] = d
    return out


def nabor_10m(sluchaj, portit_li, tf_s, tf_v):
    baza, vh, dop, kogo, vyh = BAZY[sluchaj]
    b10 = S.bary_10m(dney=DNEJ, start="2019-03-04", bumagi=("AFLT", "SBER"), sigma=0.004)
    kogo_t = {"own": ("AFLT",), "sosed": ("SBER",), "index": ("AFLT", "SBER")}[kogo] if portit_li else ()
    isp = portit_10m(b10, kogo_t)
    ist = S.istochnik_iz(S.vse_tf({"AFLT": isp["AFLT"], "SBER": isp["SBER"]}) if kogo != "index" else S.vse_tf(b10),
                         S.indeks_iz_10m(isp if kogo == "index" else b10))
    vh = {**vh, "gruppy": "tgA"} if baza == "otnositelno_gruppy" else vh
    kw = {"dop": dop} if dop else {}
    return signaly.gotovit(ist, "AFLT", "S1", pr(baza, tf_signala=tf_s, tf_vhoda=tf_v, okno=4, porog=0.8, vyhod=vyh, vhod=vh, **kw))


def reshenie_do_tc(sluchaj, tf_s, tf_v):
    chistyj, isporch = nabor_10m(sluchaj, False, tf_s, tf_v), nabor_10m(sluchaj, True, tf_s, tf_v)
    m = pd.to_datetime(chistyj.t) <= TC
    assert m.sum() > 40 and chistyj.sig[m].any(), sluchaj                              # содержательность: до TC есть сигналы
    assert not sravnit(chistyj, isporch, ~m), sluchaj                                  # порча что-то меняет после TC
    return sravnit(chistyj, isporch, m)


@pytest.mark.parametrize("tf_s,tf_v", [("1d", "1h"), ("1d", "10m"), ("4h", "10m"), ("1h", "10m")])
@pytest.mark.parametrize("sluchaj", ["beta_own", "beta_index", "gruppy_own", "gruppy_sosed", "dohodnost_otn_index", "dohodnost_own", "cena_z_own"])
def test_chestnost_vnutridnevnoj_vhod(papka, sluchaj, tf_s, tf_v):
    assert reshenie_do_tc(sluchaj, tf_s, tf_v)


def test_chestnost_mutant_sosed_dnya_D_vidno_vnutri_dnya_D_pojman(papka, monkeypatch):
    assert reshenie_do_tc("gruppy_sosed", "1d", "1h")

    def mutant(vh, drugoj):
        if drugoj is vh:
            return np.arange(vh.n, dtype=np.int64), np.ones(vh.n, dtype=bool)
        j = np.searchsorted(drugoj.t, vh.t, side="right") - 1
        return np.where(j < 0, -1, j).astype(np.int64), np.ones(vh.n, dtype=bool)
    monkeypatch.setattr(signaly, "_otobrazhenie", mutant)
    assert not reshenie_do_tc("gruppy_sosed", "1d", "1h")                              # дневной бар соседа дня D виден барам входа дня D


def test_chestnost_gruppa_chitaetsya_rovno_do_bara_t_vklyuchitelno(papka):
    """Сосед на дневном ряду с внутридневным входом: решение первого бара дня D зависит от дня D−1 соседа и не зависит от дня D."""
    a, b = nabor_10m("gruppy_sosed", False, "1d", "1h"), nabor_10m("gruppy_sosed", True, "1d", "1h")
    t = pd.to_datetime(a.t)
    den_tc = TC.normalize()
    pervye = (t >= den_tc) & (t <= TC)
    assert pervye.sum() >= 3 and sravnit(a, b, pervye)
