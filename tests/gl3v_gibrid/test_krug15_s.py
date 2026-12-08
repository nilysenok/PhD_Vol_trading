"""Круг 15 (Z25, К18): правило С и цепочка слоёв. Правило С на синтетике (годность по горизонту отдельно, выбор наименьшего М17 на full из годных, отказ при ухудшении на тесте 2019 с допуском 1e-12, отказ при выигрыше контроля, нет годных — основа);
порядок слоёв (Лп считается по ошибкам цепочки после Ог и Рс — тест различает порядок); принятие частей Б; «прогноз на d не меняется при подмене всех rv с tp > d и данных с датой > d» на настоящих рядах (13.09.2019, 24.01.2022, 15.04.2025; h5 и h22; вся цепочка, слои части Б);
мутации (г) Лп по ошибкам Г7д, (д) горизонты разом и выбор по тесту 2019, (а) порог хвоста по всей выборке на настоящих рядах."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import cepochka_s as CS, div_dop as DD, hvost as HV, krug3_g3 as K3, krug7_g7 as G7, krug15_g15 as G, krug15_tabl as T, pravila_lp as LP, pravila_rs as PS

GOR = (1, 5, 22)


def nazvaniya():
    return {CS.imya(s) for h in GOR for s in CS.KOMBINACII[h]} | {CS.imya((L,)) for L in CS.PORYADOK}


def tabl(kw=None):
    """М17 синтетика: Г7д 1,0 на всех горизонтах и срезах, каждое сочетание и слой 0,9; kw — {(вариант, h, период): значение} (период 'full' или 'T2019')."""
    d = {("G7d", h, p): 1.0 for h in GOR for p in ("full", "T2019")}
    d |= {(v, h, p): 0.9 for v in nazvaniya() for h in GOR for p in ("full", "T2019")}
    return d | (kw or {})


def M(d):
    return lambda v, h, per: d.get((v, h, per), float("nan"))


def vyb(h, d, kon=lambda L, h_: True):
    return CS.vybrat(h, M(d), kon)


def test_sem_sochetanij_kartochki_i_imena():
    assert [len(CS.KOMBINACII[h]) for h in GOR] == [1, 1, 5] and sum(len(v) for v in CS.KOMBINACII.values()) == 7
    assert CS.KOMBINACII[1] == (("Lp",),) and CS.KOMBINACII[5] == (("Lp",),) and CS.KOMBINACII[22] == (("Rs",), ("Rs", "Lp"), ("Og", "Rs"), ("Og", "Lp"), ("Og", "Rs", "Lp"))
    assert CS.imya(("Og", "Rs", "Lp")) == "G15_Og_Rs_Lp" and CS.imya(()) == "G7d" and CS.podpis(("Og", "Lp")) == "Ог + Лп" and CS.podpis(()) == "основа Г7д"
    for h in GOR:  # каждое сочетание К18 есть среди вариантов горизонта; на h22 ДКб пуст, на h1 и h5 действует
        assert {CS.imya(s) for s in CS.KOMBINACII[h]} <= set(CS.spisok_variantov(h))


def test_pravilo_s_nizhe_g7d_na_full_ne_vyshe_na_t2019_vybor_naimenshego_iz_godnyh():
    d = tabl({("G15_Rs", 22, "full"): 0.80, ("G15_Rs_Lp", 22, "full"): 0.70, ("G15_Og_Rs", 22, "full"): 0.60, ("G15_Og_Rs", 22, "T2019"): 1.0 + 1e-11, ("G15_Og_Lp", 22, "full"): 0.65, ("G15_Og_Rs_Lp", 22, "full"): 0.75})
    v = vyb(22, d)
    assert v["vybrano"] == ("Og", "Lp")  # Ог+Рс (0,60) на т2019 выше на 1e-11 — не годно; из годных 0,65 меньше всех
    g = {r["imya"]: r for r in v["rows"]}
    assert not g["G15_Og_Rs"]["godno"] and "т2019 выше" in g["G15_Og_Rs"]["prichina"] and all(g[k]["godno"] for k in g if k != "G15_Og_Rs")
    d[("G15_Og_Rs", 22, "T2019")] = 1.0 + 1e-13  # в пределах допуска 1e-12 — годно и наименьшее
    assert vyb(22, d)["vybrano"] == ("Og", "Rs")
    d[("G15_Og_Rs", 22, "full")] = 1.0  # на full равно Г7д — не годно (строго ниже)
    r = {x["imya"]: x for x in vyb(22, d)["rows"]}["G15_Og_Rs"]
    assert not r["godno"] and "на full не ниже" in r["prichina"]


def test_pravilo_s_kontrol_vhodyashchego_sloya_i_net_godnyh():
    d = tabl()
    v = vyb(22, d, lambda L, h: L != "Og")  # контроль Ог дал выигрыш: все сочетания с Ог не годны
    g = {r["imya"]: r for r in v["rows"]}
    assert [k for k in g if not g[k]["godno"]] == ["G15_Og_Rs", "G15_Og_Lp", "G15_Og_Rs_Lp"] and "контроль Ог" in g["G15_Og_Rs"]["prichina"] and v["vybrano"] in (("Rs",), ("Rs", "Lp"), ("Og", "Rs"))
    plokho = tabl({(x, 22, "full"): 1.0 for x in nazvaniya()})
    n = vyb(22, plokho)
    assert n["vybrano"] is None and CS.imya(n["vybrano"] or ()) == "G7d" and not any(r["godno"] for r in n["rows"])  # годных нет — цепочка С равна основе


def test_ravnye_znacheniya_beretsya_pervoe_po_spisku_kartochki():
    assert vyb(22, tabl())["vybrano"] == ("Rs",)  # все 0,9: первое в списке


def test_mutaciya_d_gorizonty_razom_lovitsya(monkeypatch):
    d = tabl({("G15_Lp", 22, "full"): 1.1, ("G15_Lp", 22, "T2019"): 1.1})  # Лп плох на h22, хорош на h1 и h5
    assert vyb(1, d)["vybrano"] == ("Lp",) and vyb(5, d)["vybrano"] == ("Lp",)  # по правилу С h1 и h5 оцениваются отдельно
    with monkeypatch.context() as mp:
        mp.setattr(CS, "gorizonty_proverki", lambda h: GOR)
        assert vyb(1, d)["vybrano"] is None  # «все горизонты разом» теряет годный h1 — мутация видна


def test_mutaciya_d_vybor_po_testu_2019_lovitsya(monkeypatch):
    d = tabl({("G15_Rs", 22, "full"): 0.80, ("G15_Rs", 22, "T2019"): 0.50, ("G15_Rs_Lp", 22, "full"): 0.70, ("G15_Rs_Lp", 22, "T2019"): 0.95})
    assert vyb(22, d)["vybrano"] == ("Rs", "Lp")  # наименьшее на full
    with monkeypatch.context() as mp:
        mp.setattr(CS, "klyuch_vybora", lambda M_, v, h: M_(v, h, "T2019"))
        assert vyb(22, d)["vybrano"] == ("Rs",)  # выбор по т2019 — другой состав


# ---- принятие частей Б -------------------------------------------------------------------------------------------------------------------------
def rez_b(kw=None):
    kw, rows = kw or {}, []
    for h in GOR:
        for per in ("full", "T2019"):
            for v, m in (("G7d", 1.0), ("G15_DKb", 0.9), ("G15_Rh", 0.9), ("G15_DKb_k", 1.0), ("G15_Rh_k", 1.0)):
                if h == 22 and v.startswith("G15_DKb"):
                    continue
                rows.append(dict(h=h, period=per, pravilo=v, m17=kw.get((v, h, per), m)))
    return pd.DataFrame(rows)


def reshit_b(kw=None):
    r = rez_b(kw)
    izm = {(L, h): not (L == "DKb" and h == 22) for L in ("DKb", "Rh") for h in GOR}
    pr = T.prinyatie_b(r, izm, T.kontrol_vse(r))
    return pr, T.baza_g15p(pr)


def test_prinyatie_chasti_b_i_baza_g15p():
    pr, (baza, imya) = reshit_b()
    assert baza == (1, 1) and imya == "G15_DKb_Rh" and pr["DKb"]["ne_pust_na"] == [1, 5] and pr["Rh"]["ne_pust_na"] == [1, 5, 22]
    pr, (baza, imya) = reshit_b({("G15_Rh", 22, "T2019"): 1.0 + 1e-11})  # на т2019 выше на 1e-11 — Рх не принят
    assert baza == (1, 0) and imya == "G15_DKb" and "т2019 выше" in pr["Rh"]["prichina"]
    pr, (baza, imya) = reshit_b({("G15_DKb", 5, "full"): 1.0, ("G15_Rh_k", 1, "full"): 0.95})  # ДКб на h5 равен Г7д на full; контроль Рх дал выигрыш
    assert baza == (0, 0) and imya == "G7d" and "на full не ниже" in pr["DKb"]["prichina"] and "контроль" in pr["Rh"]["prichina"]


def test_ischez_kontrol_ne_nizhe_g7d():
    from models_v2.gl3v.gibrid import krug14_tabl as T14
    assert T14.ischez(1.0, 1.0) and not T14.ischez(1.0, 0.99999)


# ---- порядок слоёв на настоящих рядах -----------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ktx():
    return DD.kontekst()


def srez(h, a, b):
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
    return df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True), cols


@pytest.fixture(scope="module")
def x5(ktx):
    df, cols = srez(5, "2017-01-03", "2019-12-31")
    return CS.podgotovka(5, df, cols, ktx)


def test_g7d_sovpadaet_s_ryadom_kruga_13_i_cepochka_bez_sloev_est_g7d(x5):
    old = pd.read_parquet(G.G14.K13_D / "G7d_full_h5.parquet")
    old = old[old["date"] <= "2019-12-31"].sort_values(["ticker", "date"]).reset_index(drop=True)
    np.testing.assert_allclose(CS.cepochka15(x5)[0], old["f"].to_numpy(), rtol=1e-12, atol=0)
    np.testing.assert_array_equal(CS.cepochka15(x5)[0], x5["f0"])


def test_lp_poslednim_i_schitaetsya_po_oshibkam_cepochki_posle_og_i_rs(x5, monkeypatch):
    tid, date, tp, rv = x5["c"]["a"]
    f_do, _, _ = CS.cepochka15(x5, ("Og", "Rs"))
    f, ex, _ = CS.cepochka15(x5, ("Og", "Rs", "Lp"))
    m = LP.mnozhiteli_lp(date, tp, rv, f_do)["m"]
    m0 = LP.mnozhiteli_lp(date, tp, rv, x5["f0"])["m"]
    np.testing.assert_array_equal(ex["lp_m"], m)
    np.testing.assert_allclose(f, f_do * m, rtol=1e-15)  # Лп умножает готовый прогноз последним
    assert np.abs(m / m0 - 1).max() > 1e-3 and np.abs(f_do / x5["f0"] - 1).max() > 1e-3  # порядок различим: ошибки цепочки с Ог и Рс ≠ ошибки Г7д
    with monkeypatch.context() as mp:
        mp.setattr(CS, "oshibki_lp", lambda f_, x_: x_["f0"])  # мутация (г): Лп по ошибкам Г7д
        fm, em, _ = CS.cepochka15(x5, ("Og", "Rs", "Lp"))
    np.testing.assert_array_equal(em["lp_m"], m0)
    assert np.abs(fm / f - 1).max() > 1e-3  # результат отличается — мутация видна


def test_og_potom_rs_ocenivaetsya_po_vyhodu_og_i_sloi_do_252_dat_ne_dejstvuyut(x5):
    tid, date, tp, rv = x5["c"]["a"]
    og = x5["og"]
    R = PS.sloj_rs(date, tp, rv, tid, og["E"], og["E0"], x5["s2"])
    f, ex, _ = CS.cepochka15(x5, ("Og", "Rs"))
    np.testing.assert_array_equal(f, G7.cepochka7(R["E"], R["E0"], x5["c"], 1, 1)[0])  # ансамбль → Ог → Рс → слои выходных сессий и ДК
    _, dj, nk_ = G.PL.kalendar(date, tp)
    nk = nk_[dj]
    fo = CS.cepochka15(x5, ("Og",))[0]
    assert (fo[nk < 252] == x5["f0"][nk < 252]).all()  # Ог до 252 известных дат прогноз не меняет
    fh = CS.cepochka15(x5, (), (0, 1))[0]
    np.testing.assert_allclose(fh[nk < 252], x5["f0"][nk < 252], rtol=1e-13)  # Рх — тоже


def test_variant_lp_est_g7d_na_lp_i_kontrol_lp_otlichaetsya(x5):
    f, _, _ = CS.cepochka15(x5, ("Lp",))
    fk, _, _ = CS.cepochka15(x5, ("Lp",), kontrol="Lp")
    assert np.abs(f / fk - 1).max() > 1e-3 and np.abs(f / x5["f0"] - 1).max() > 1e-3


# ---- утечка на настоящих рядах -----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("h", [5, 22])
@pytest.mark.parametrize("d", list(G.DATY_UTECHKI))
def test_utechka_nastoyashchie_ryady_prognoz_na_d_ne_menyaetsya(ktx, d, h):
    a, b = G.DATY_UTECHKI[d]
    df, cols = srez(h, a, b)
    r = G.utechka(df, cols, ktx, (d,), h)
    assert r["utechka"] == 0.0
    assert {k: v for k, v in r.items() if k.startswith("aktiven")} == dict(aktiven_og=1.0, aktiven_rs=1.0, aktiven_rh=1.0, aktiven_lp=1.0, aktiven_dkb=1.0)  # слои действуют на проверяемых строках: подмена не вхолостую


def test_mutaciya_a_porog_hvosta_po_vsej_vyborke_lovitsya_na_nastoyashchih_ryadah(ktx, monkeypatch):
    a, b = G.DATY_UTECHKI["2022-01-24"]
    df, cols = srez(5, a, b)
    assert G.utechka(df, cols, ktx, ("2022-01-24",), 5)["utechka"] == 0.0
    with monkeypatch.context() as mp:
        mp.setattr(HV, "konec_proshlogo", lambda ds, T_: np.full(T_, len(ds)))
        assert G.utechka(df, cols, ktx, ("2022-01-24",), 5)["utechka"] > 0  # Ог и Рх с порогом по всей выборке — утечка


def test_podmena15_menyaet_yachejki_ryadov_pula_po_otdelnosti(ktx):
    df, cols = srez(5, "2017-01-03", "2017-06-30")
    d2, _ = G.podmena15(df, cols, ktx, np.datetime64("2017-03-31"))
    pz = (df["date"] > "2017-03-31").to_numpy()
    r = d2.loc[pz, ["f_harj", "f_lgbm", "f_xgb"]].to_numpy() / df.loc[pz, ["f_harj", "f_lgbm", "f_xgb"]].to_numpy()
    assert np.abs(r[:, 0] / r[:, 1] - 1).max() > 0.05  # множители строки разные у компонент: s² меняется
    assert (d2.loc[~pz, cols].to_numpy() == df.loc[~pz, cols].to_numpy()).all()
