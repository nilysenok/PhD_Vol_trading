"""K23, G4, честность `ostatok_beta_gruppy` и `ostatok_dva`: порча баров ПОСЛЕ момента TC (бумаги, индекса, соседей) не меняет решения (sig, выход, z) баров входа не позже TC.
(а) 1d/1d — порча после бара k; (б) внутридневной вход на 10-минутках (1d/1h, 1d/10m, 4h/10m, 1h/10m). Контроль значимости: порча что-то меняет после TC, до TC есть
сигналы. Мутанты: «доходность бара t+1 в сигнале бара t», «сосед дня D виден внутри дня D при внутридневном входе». Синтетика, сети нет."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import novye_bazy, signaly
from test_kontr_pr_k21_baza import VYH, kadry, pr, ryad_cen
from test_kontr_pr_k21_chestnost import DNEJ, K, TC, portit, portit_10m, sravnit

# имя случая: (baza, vhod-добавка, кто портится: own | index | sosed)
BAZY = {
    "bg_own": ("ostatok_beta_gruppy", {"beta_okno": 60}, "own"),
    "bg_sosed": ("ostatok_beta_gruppy", {"beta_okno": 60}, "sosed"),
    "dva_own": ("ostatok_dva", {"beta_okno": 60}, "own"),
    "dva_index": ("ostatok_dva", {"beta_okno": 60}, "index"),
    "dva_sosed": ("ostatok_dva", {"beta_okno": 60}, "sosed"),
}


@pytest.fixture
def papka(tmp_path, monkeypatch):
    (tmp_path / "tgA.csv").write_text("ticker,gruppa\nA,g\nB,g\nC,g\nAFLT,h\nSBER,h\n", encoding="utf-8")
    monkeypatch.setattr(novye_bazy, "PAPKA", tmp_path)


def nabory_1d(sluchaj, portit_li, sid="S1"):
    baza, vh, kogo = BAZY[sluchaj]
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
    return signaly.gotovit(ist, "A", sid, pr(baza, sid, okno=6, porog=0.7, vyhod=VYH, vhod={**vh, "gruppy": "tgA"}))


@pytest.mark.parametrize("sid", ["S1", "S2"])
@pytest.mark.parametrize("sluchaj", sorted(BAZY))
def test_chestnost_1d_porcha_posle_bara_k_ne_menyaet_resheniya_do_k(papka, sluchaj, sid):
    chistyj, isporch = nabory_1d(sluchaj, False, sid), nabory_1d(sluchaj, True, sid)
    m = np.arange(len(chistyj.sig)) <= K
    assert chistyj.sig[m].any() or sid == "S2"
    assert not np.array_equal(chistyj.sig[~m], isporch.sig[~m]) or not np.allclose(chistyj.zz[~m], isporch.zz[~m], equal_nan=True)   # порча значима
    assert sravnit(chistyj, isporch, m)


@pytest.mark.parametrize("sluchaj", ["bg_own", "dva_own"])
def test_chestnost_1d_mutant_dohodnost_bara_t_plus_1_pojman(papka, monkeypatch, sluchaj):
    m = np.arange(420) <= K
    assert sravnit(nabory_1d(sluchaj, False), nabory_1d(sluchaj, True), m)
    ish = novye_bazy.dohodnosti
    monkeypatch.setattr(novye_bazy, "dohodnosti", lambda q: np.r_[ish(q)[1:], np.nan])
    assert not sravnit(nabory_1d(sluchaj, False), nabory_1d(sluchaj, True), m)


# --- (б) внутридневной вход ----------------------------------------------------------------------------------------------------------

def nabor_10m(sluchaj, portit_li, tf_s, tf_v):
    baza, vh, kogo = BAZY[sluchaj]
    b10 = S.bary_10m(dney=DNEJ, start="2019-03-04", bumagi=("AFLT", "SBER"), sigma=0.004)
    kogo_t = {"own": ("AFLT",), "sosed": ("SBER",), "index": ("AFLT", "SBER")}[kogo] if portit_li else ()
    isp = portit_10m(b10, kogo_t)
    ist = S.istochnik_iz(S.vse_tf({"AFLT": isp["AFLT"], "SBER": isp["SBER"]}) if kogo != "index" else S.vse_tf(b10),
                         S.indeks_iz_10m(isp if kogo == "index" else b10))
    vh = {**vh, "beta_okno": 60 if tf_s == "1d" else 100, "gruppy": "tgA"}
    return signaly.gotovit(ist, "AFLT", "S1", pr(baza, tf_signala=tf_s, tf_vhoda=tf_v, okno=4, porog=0.8, vyhod=VYH, vhod=vh))


def reshenie_do_tc(sluchaj, tf_s, tf_v):
    chistyj, isporch = nabor_10m(sluchaj, False, tf_s, tf_v), nabor_10m(sluchaj, True, tf_s, tf_v)
    m = pd.to_datetime(chistyj.t) <= TC
    assert m.sum() > 40 and chistyj.sig[m].any(), sluchaj                              # содержательность: до TC есть сигналы
    assert not sravnit(chistyj, isporch, ~m), sluchaj                                  # порча что-то меняет после TC
    return sravnit(chistyj, isporch, m)


@pytest.mark.parametrize("tf_s,tf_v", [("1d", "1h"), ("1d", "10m"), ("4h", "10m"), ("1h", "10m")])
@pytest.mark.parametrize("sluchaj", sorted(BAZY))
def test_chestnost_vnutridnevnoj_vhod(papka, sluchaj, tf_s, tf_v):
    assert reshenie_do_tc(sluchaj, tf_s, tf_v)


@pytest.mark.parametrize("sluchaj", ["bg_sosed", "dva_sosed"])
def test_chestnost_mutant_sosed_dnya_D_vidno_vnutri_dnya_D_pojman(papka, monkeypatch, sluchaj):
    assert reshenie_do_tc(sluchaj, "1d", "1h")

    def mutant(vh, drugoj):
        if drugoj is vh:
            return np.arange(vh.n, dtype=np.int64), np.ones(vh.n, dtype=bool)
        j = np.searchsorted(drugoj.t, vh.t, side="right") - 1
        return np.where(j < 0, -1, j).astype(np.int64), np.ones(vh.n, dtype=bool)
    monkeypatch.setattr(signaly, "_otobrazhenie", mutant)
    assert not reshenie_do_tc(sluchaj, "1d", "1h")
