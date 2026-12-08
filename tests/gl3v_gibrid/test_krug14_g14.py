"""Круг 14 (Z24, К17): цепочка Г14 = Г7д с Ог, Ос и Лх на настоящих рядах (срез h5, 2017 – середина 2019 года) и правило принятия. Г7д воспроизводит ряд круга 13; порядок ансамбль → Ог → Ос → ДК и В4 → Лх (Лх последним, Ос оценивается по ряду после Ог);
«прогноз на d не меняется при подмене всех rv с tp > d и данных с датой > d» на настоящих рядах (13.09.2019, 24.01.2022, 15.04.2025; h5 и h22); мутации (а) квантиль по всей выборке, (е) Ог и Ос на слагаемом g² и на строках выходных сессий;
известные ответы правила принятия, критерия «выигрыша нет», числа общих скачков по годам."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import div_dop as DD, hvost as HV, krug3_g3 as K3, krug6_g6 as G6, krug7_g7 as G7, krug13_g13 as G13, krug14_g14 as G, krug14_tabl as T, pravila_og as OG, pravila_os as OS, pravila_ps as PPS


def srez(h, a, b):
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
    return df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True), cols


@pytest.fixture(scope="module")
def ktx():
    return DD.kontekst()


@pytest.fixture(scope="module")
def H():
    return G.istochnik_h1("full")


@pytest.fixture(scope="module")
def r5(ktx, H):
    df, cols = srez(5, "2017-01-03", "2019-06-28")
    return df, cols, G.schitat_h(5, df, cols, ktx, H)


def test_g7d_sovpadaet_s_ryadom_kruga_13_do_1e_12(r5):
    df, _, r = r5
    old = pd.read_parquet(G.K13_D / "G7d_full_h5.parquet")
    old = old[old["date"] <= "2019-06-28"].sort_values(["ticker", "date"]).reset_index(drop=True)
    assert (old["ticker"].to_numpy() == df["ticker"].to_numpy()).all() and (old["date"].to_numpy() == df["date"].to_numpy()).all()
    np.testing.assert_allclose(r["F"]["G7d"], old["f"].to_numpy(), rtol=1e-12, atol=0)


def test_vse_varianty_konechny_polozhitelny_i_kazhdyj_sloj_dejstvuet(r5):
    df, _, r = r5
    assert set(r["F"]) == {*T.SOSTAVY, *T.KONTROLI}
    for k, v in r["F"].items():
        assert len(v) == len(df) and np.isfinite(v).all() and (v > 0).all(), k
    for k in ("G14_Og", "G14_Os", "G14_Lh", "G14"):
        assert np.abs(r["F"][k] / r["F"]["G7d"] - 1).max() > 1e-4, k  # слои действуют на этой ленте
    nk = r["ekstra"]["nk_izv"]
    for k in ("G14_Og", "G14_Os", "G14_Lh", "G14"):
        assert (r["F"][k][nk < 252] == r["F"]["G7d"][nk < 252]).all(), k  # до 252 известных дат ни один слой прогноз не меняет


def test_lh_poslednim_og_pered_os_i_os_ocenivaetsya_po_ryadu_posle_og(r5, ktx):
    df, cols, r = r5
    ex = r["ekstra"]
    np.testing.assert_allclose(r["F"]["G14_Lh"], r["F"]["G7d"] * ex["lh_m"], rtol=1e-14)  # Лх умножает готовый прогноз Г7д
    d = r["d"]
    c = G6.kontekst(d)
    E, E0 = G13.ansambl(d, cols, c)
    tid, date, tp, rv = c["a"]
    og = OG.sloj_og(date, tp, rv, tid, E, E0, G.PK.ln_s(d, cols, 5))
    y = OS.yach_os(OS.sostoyanie(date, r["obsch"], PPS.kalendar_obshchij(G.istochnik_h1("full"))))
    f_os, e_os = G.cepochka14(E, E0, c, ex["nk_izv"], None, y)
    f_og_os, e_og_os = G.cepochka14(E, E0, c, ex["nk_izv"], og, y)
    np.testing.assert_array_equal(f_os, r["F"]["G14_Os"])
    np.testing.assert_array_equal(f_og_os, r["F"]["G14_Og_Os"])
    assert np.abs(e_og_os["os_m"] - e_os["os_m"]).max() > 1e-6  # множитель Ос оценён по ряду после Ог, а не по ансамблю
    f0, _ = G.cepochka14(E, E0, c, ex["nk_izv"])
    np.testing.assert_array_equal(f0, r["F"]["G7d"])  # без слоёв — цепочка Г7д


def test_kontroli_otlichayutsya_ot_sloev_i_ne_zavisyat_ot_poryadka_strok(r5):
    _, _, r = r5
    for L, k in (("G14_Og", "G14_Og_k"), ("G14_Os", "G14_Os_k"), ("G14_Lh", "G14_Lh_k")):
        assert np.abs(r["F"][k] / r["F"][L] - 1).max() > 1e-4, k


# ---- мутация (е) на настоящих рядах ------------------------------------------------------------------------------------------------------------
def test_mutaciya_e_og_na_g2_i_os_na_g2_i_vyhodnyh_lovyatsya(r5, ktx, H, monkeypatch):
    df, cols, r = r5
    gap = (r["d"]["div_s_gap_tp"] == 1).to_numpy()
    assert gap.any()  # сессий выходного дня до 2025 года нет: мутация на строках выходных сессий — на синтетике (`test_krug14_os`)
    with monkeypatch.context() as mp:
        mp.setattr(OG, "vhod_og", lambda E, E0: E)
        m = G.schitat_h(5, df, cols, ktx, H)
    assert np.abs(m["F"]["G14_Og"][gap] / r["F"]["G14_Og"][gap] - 1).max() > 1e-3  # Ог на g² меняет прогноз строк гэпа
    with monkeypatch.context() as mp:
        mp.setattr(PPS, "maska_primeneniya", lambda gap_, ex_: np.ones(len(gap_), bool))
        m = G.schitat_h(5, df, cols, ktx, H)
    assert np.abs(m["F"]["G14_Os"][gap] / r["F"]["G14_Os"][gap] - 1).max() > 1e-3  # Ос на g² меняет прогноз строк гэпа


# ---- утечка на настоящих рядах ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("h", [5, 22])
@pytest.mark.parametrize("d", list(G.DATY_UTECHKI))
def test_utechka_nastoyashchie_ryady_prognoz_na_d_ne_menyaetsya(ktx, H, d, h):
    a, b = G.DATY_UTECHKI[d]
    df, cols = srez(h, a, b)
    r = G.utechka(df, cols, ktx, H, (d,), h)
    assert r["utechka"] == 0.0
    assert {k: v for k, v in r.items() if k.startswith("aktiven")} == dict(aktiven_og=1.0, aktiven_os=1.0, aktiven_lh=1.0, aktiven_podmena=1.0)  # три слоя действуют на проверяемых строках, подмена идёт не вхолостую


def test_mutaciya_a_kvantil_po_vsej_vyborke_lovitsya_na_nastoyashchih_ryadah(ktx, H, monkeypatch):
    a, b = G.DATY_UTECHKI["2022-01-24"]
    df, cols = srez(5, a, b)
    assert G.utechka(df, cols, ktx, H, ("2022-01-24",), 5)["utechka"] == 0.0
    with monkeypatch.context() as mp:
        mp.setattr(HV, "konec_proshlogo", lambda ds, T_: np.full(T_, len(ds)))
        assert G.utechka(df, cols, ktx, H, ("2022-01-24",), 5)["utechka"] > 0


# ---- источники скачков и число общих скачков по годам -------------------------------------------------------------------------------------------
def test_istochnik_h1_t2019_i_y2026_sostav_i_granica_dat():
    full, t19, y = (G.istochnik_h1(p) for p in ("full", "T2019", "Y2026"))
    assert t19["date"].dt.year.max() == 2019 and (t19[t19["date"].dt.year <= 2018].shape[0] == full[full["date"].dt.year <= 2018].shape[0])
    assert max(x["tp"].max() for x in (full, t19, y)) <= pd.Timestamp("2026-02-27") and y["date"].max() >= pd.Timestamp("2026-01-05")
    assert full.shape[0] == 39488 and (full["ticker"].nunique() == 17)


def test_chislo_obshchih_skachkov_po_godam_izvestnyj_otvet(H):
    t = G.T.obshchie_skachki({"full": H})
    g = t[t["razdel"] == "god"].set_index("god")["chislo_obshchih"]
    own = H.assign(sk=H["rv"] >= 4 * H["f"]).query("sk").groupby("tp")["ticker"].nunique()  # независимый подсчёт
    own = own[own >= 5].groupby(own[own >= 5].index.year).size()
    assert g.to_dict() == {2017: 2, 2018: 1, 2019: 0, 2020: 3, 2021: 1, 2022: 11, 2023: 2, 2024: 3, 2025: 5}
    assert {k: v for k, v in g.to_dict().items() if v} == own.to_dict() and (t[t["razdel"] == "data"]["chislo_bumag"] >= 5).all() and len(t[t["razdel"] == "data"]) == 28


# ---- правило принятия -------------------------------------------------------------------------------------------------------------------------
def rez_df(kw=None):
    """REZ-строки М17: Г7д 1,0; слои 0,9 (ниже); контроли 1,0; kw — {(вариант, h, период): значение}."""
    kw, rows = kw or {}, []
    for h in (1, 5, 22):
        for per in ("full", "T2019"):
            for v, m in (("G7d", 1.0), ("G14_Og", 0.9), ("G14_Os", 0.9), ("G14_Lh", 0.9), ("G14_Og_k", 1.0), ("G14_Os_k", 1.0), ("G14_Lh_k", 1.0)):
                rows.append(dict(h=h, period=per, pravilo=v, m17=kw.get((v, h, per), m)))
    return pd.DataFrame(rows)


def izm(**ne):
    return {(L, h): not (L in ne and h in ne[L]) for L in ("Og", "Os", "Lh") for h in (1, 5, 22)}


def reshit(kw=None, **ne):
    r, i = rez_df(kw), izm(**ne)
    return T.prinyatie(r, i, T.kontrol(r))


def test_ischez_kontrol_ne_nizhe_g7d():
    assert T.ischez(1.0, 1.0) and T.ischez(1.0, 1.1) and not T.ischez(1.0, 0.99999)


def test_prinyatie_full_nizhe_t2019_ne_vyshe_kontrol_bez_vyigrysha():
    pr = reshit()
    assert all(pr[L]["prinyat"] for L in pr) and T.imya_g14p(pr) == "G14"
    pr = reshit({("G14_Os", 5, "full"): 1.0})  # на h5 full равно (не ниже) — не принят
    assert not pr["Os"]["prinyat"] and "h5" in pr["Os"]["prichina"] and T.imya_g14p(pr) == "G14_Og_Lh"
    assert not reshit({("G14_Lh", 22, "T2019"): 1.0 + 1e-11})["Lh"]["prinyat"]  # на т2019 выше на 1e-11 (> допуска 1e-12)
    assert reshit({("G14_Lh", 22, "T2019"): 1.0 + 1e-13})["Lh"]["prinyat"]  # в пределах допуска
    pr = reshit({("G14_Og_k", 5, "full"): 0.99})  # контроль дал выигрыш
    assert not pr["Og"]["prinyat"] and "контроль" in pr["Og"]["prichina"] and T.imya_g14p(pr) == "G14_Os_Lh"


def test_prinyatie_pustoj_gorizont_ne_schitaetsya_a_pustoj_vezde_ne_prinyat():
    pr = reshit({("G14_Og", 1, "full"): 1.0, ("G14_Og", 1, "T2019"): 1.5}, Og=(1,))  # на h1 Ог пуст — h1 не оценивается
    assert pr["Og"]["prinyat"] and pr["Og"]["ne_pust_na"] == [5, 22]
    pr = reshit(Og=(1, 5, 22))
    assert not pr["Og"]["prinyat"] and "пуст" in pr["Og"]["prichina"]
    pr = reshit({("G14_Og", 5, "full"): 1.0}, Os=(1, 5, 22), Lh=(1, 5, 22))
    assert T.imya_g14p(pr) == "G7d" and not any(pr[L]["prinyat"] for L in pr)  # ничего не принято — Г14п = Г7д
