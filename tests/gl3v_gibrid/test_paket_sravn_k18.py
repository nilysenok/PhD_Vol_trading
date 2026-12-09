"""Пакет Z38: сравнение цепочек Г7д, Г18д, Г18р, С18р. Попарные тесты «следующая против предыдущей» на синтетике с известным ответом (каждая следующая лучше: плюс и малое p, 17 бумаг лучше; равные ряды — p = 1;
следующая хуже — минус), мутация «знак наоборот» ловится; сумма разностей по годам = разность М17; сопряжение строк четырёх цепочек; на настоящих рядах — число бумаг и разность М17 из файлов рядов
(кругов 13 и 18) против записанной таблицы (если она есть)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import metr, paket_sravn_k18 as SK
from tests.gl3v_gibrid.test_paket import panel17
from tests.gl3v_gibrid.test_paket_s import REPO

GOR = (1, 5, 22)
CEPI = SK.CEPI
PARY = SK.PARY


def sreza(sig: dict, seed: int = 5) -> dict:
    """Срезы синтетики: 17 бумаг, 02.01.2017 – 02.02.2026; f_<цепочка> = rv·exp(σ·ε) — чем меньше σ, тем лучше ряд."""
    M = panel17(pd.bdate_range("2017-01-02", "2026-02-02"), {f"f_{c}": s for c, s in sig.items()}, seed=seed)
    full = M[M["date"] <= "2025-12-31"].reset_index(drop=True)
    t19 = M[(M["date"] >= "2018-11-01") & (M["date"] <= "2019-12-31")].reset_index(drop=True)
    return {(p, h): x for h in GOR for p, x in (("full", full), ("T2019", t19), ("full2026", M))}


LESTNICA = dict(G7d=0.7, G18d=0.5, G18r=0.3, S18r=0.1)  # каждая следующая лучше предыдущей


def qlike_m17(P: pd.DataFrame, col: str, y0=0, y1=9999) -> float:
    P = P[(P["date"].dt.year >= y0) & (P["date"].dt.year <= y1)]
    r = P["rv"] / P[col]
    return float((r - np.log(r) - 1).groupby(P["ticker"]).mean().mean())


@pytest.fixture(scope="module")
def tab_lestnica():
    return SK.tablica(sreza(LESTNICA))


def test_kazhdaya_sleduyushchaya_luchshe_izvestnyj_otvet(tab_lestnica):
    t, D = tab_lestnica, sreza(LESTNICA)
    for a, b in PARY:
        for h in GOR:
            r = t[(t["razdel"] == "shest_chisel") & (t["period"] == "2017–2025") & (t["h"] == h)].iloc[0]
            assert r[f"raznost_{a}_{b}"] == pytest.approx(qlike_m17(D[("full", h)], f"f_{a}") - qlike_m17(D[("full", h)], f"f_{b}"), abs=1e-12) and r[f"raznost_{a}_{b}"] < 0  # минус — следующая лучше
            c = t[(t["razdel"] == "po_bumagam_chislo") & (t["period"] == "2017–2025") & (t["h"] == h) & (t["klyuch"] == SK.para(a, b))].iloc[0]
            assert (c["chislo_luchshe"], c["chislo_ravno"], c["chislo_huzhe"]) == (17, 0, 0)
            p = t[(t["razdel"] == "poparno") & (t["period"] == "2017–2025") & (t["h"] == h) & (t["para"] == SK.para(a, b))].iloc[0]
            assert p["mean_d"] > 0 and p["dm"] > 0 and p["p1"] < 1e-6 and p["p2"] == pytest.approx(2 * p["p1"], rel=1e-9) and p["p2_hln"] < 1e-6
            assert p["mean_d"] * p["T"] == pytest.approx(-p["raznost"], rel=1e-9)  # сумма d_t = М17(предыдущая) − М17(следующая)
            assert p["p2_holm3h"] >= p["p2"] and p["p2_hln_holm3h"] >= p["p2_hln"]


def test_poparno_chetyre_sreza_i_tri_pary(tab_lestnica):
    p = tab_lestnica[tab_lestnica["razdel"] == "poparno"]
    assert len(p) == 3 * 4 * 3  # три пары × четыре среза (full, без 2022, т2019, по 03.02.2026) × три горизонта
    assert set(p["period"]) == {"2017–2025", "2017–2025 без 2022", "тест 2019", "2017–03.02.2026 (пул 2026)"}
    assert set(p["para"]) == {"Г18д против Г7д", "Г18р против Г18д", "С18р против Г18р"}


def test_ravnye_ryady_chislo_ravno_i_p_edinica():
    D = sreza(dict(G7d=0.3))
    D = {k: v.assign(f_G18d=v["f_G7d"], f_G18r=v["f_G7d"], f_S18r=v["f_G7d"]) for k, v in D.items()}
    t = SK.tablica(D)
    c = t[(t["razdel"] == "po_bumagam_chislo") & (t["period"] == "2017–2025")]
    assert (c["chislo_ravno"] == 17).all() and (c["chislo_luchshe"] == 0).all() and (c["chislo_huzhe"] == 0).all()
    p = t[(t["razdel"] == "poparno") & (t["period"] == "2017–2025")]
    assert (p["p2"] == 1.0).all() and (p["mean_d"] == 0.0).all() and (p["raznost"] == 0.0).all()


def test_sleduyushchaya_huzhe_znak_obratnyj():
    t = SK.tablica(sreza(dict(G7d=0.1, G18d=0.3, G18r=0.5, S18r=0.7)))  # каждая следующая хуже
    p = t[(t["razdel"] == "poparno") & (t["period"] == "2017–2025")]
    assert (p["mean_d"] < 0).all() and (p["p1"] > 0.99).all() and (p["raznost"] > 0).all()
    c = t[(t["razdel"] == "po_bumagam_chislo") & (t["period"] == "2017–2025")]
    assert (c["chislo_huzhe"] == 17).all()


def test_tolko_odna_para_luchshe_ostalnye_ravny():
    """Г18д лучше Г7д, Г18р = Г18д, С18р = Г18р: у первой пары 17 бумаг лучше, у двух других — равны."""
    D = sreza(dict(G7d=0.6, G18d=0.1))
    D = {k: v.assign(f_G18r=v["f_G18d"], f_S18r=v["f_G18d"]) for k, v in D.items()}
    t = SK.tablica(D)
    c = t[(t["razdel"] == "po_bumagam_chislo") & (t["period"] == "2017–2025") & (t["h"] == 1)].set_index("klyuch")
    assert c.loc["Г18д против Г7д", "chislo_luchshe"] == 17
    assert c.loc["Г18р против Г18д", "chislo_ravno"] == 17 and c.loc["С18р против Г18р", "chislo_ravno"] == 17
    p = t[(t["razdel"] == "poparno") & (t["period"] == "2017–2025") & (t["h"] == 1)].set_index("para")
    assert p.loc["Г18д против Г7д", "p2"] < 1e-6 and p.loc["Г18р против Г18д", "p2"] == 1.0


def test_mutaciya_znak_poparnogo_testa_naoborot_lovitsya(monkeypatch):
    """Подмена `d_t` аргументами наоборот: свойство «следующая лучше → mean_d > 0, p одностороннее мало» перестаёт выполняться."""
    D = sreza(LESTNICA)

    def verno() -> bool:
        p = [r for r in SK.poparno(D) if r["period"] == "2017–2025" and r["h"] == 1]
        return all(r["mean_d"] > 0 and r["p1"] < 0.01 for r in p)

    assert verno()
    orig = metr.d_t
    monkeypatch.setattr(SK.metr, "d_t", lambda P, a, b, god=(2017, 2025), *k, **w: orig(P, b, a, god, *k, **w))
    assert not verno()


def test_po_godam_summa_vklada_raznosti_ravna_raznosti_m17(tab_lestnica):
    t = tab_lestnica
    for h in GOR:
        y = t[(t["razdel"] == "po_godam") & (t["period"] == "2017–2025") & (t["h"] == h)]
        r = t[(t["razdel"] == "shest_chisel") & (t["period"] == "2017–2025") & (t["h"] == h)].iloc[0]
        assert len(y) == 9
        for a, b in PARY:
            assert y[f"vklad_raznost_{a}_{b}"].sum() == pytest.approx(r[f"raznost_{a}_{b}"], abs=1e-12)
        assert t[(t["razdel"] == "po_godam") & (t["period"].str.startswith("05.01")) & (t["h"] == h)]["klyuch"].tolist() == ["2026"]


def test_rmse_mae_chetyre_cepochki_izvestnyj_otvet():
    D = sreza(dict(G7d=0.6, G18d=0.6, G18r=0.6, S18r=0.6))
    D = {k: v.assign(f_G18d=v["rv"], f_S18r=v["rv"] * 2) for k, v in D.items()}  # Г18д — точный ряд, С18р — вдвое выше RV
    r = SK.rmse_mae(D)
    x = next(r_ for r_ in r if r_["period"] == "2017–2025" and r_["h"] == 1)
    assert x["rmse_G18d"] == 0.0 and x["mae_G18d"] == 0.0 and x["rmse_S18r"] > 0
    P = D[("full", 1)]
    assert x["mae_S18r"] == pytest.approx(float((P["rv"]).mean()) * 1e4, rel=1e-12)  # |2·rv − rv| = rv


def test_soedinit_otkaz_pri_raznyh_klyuchah_i_rv():
    D = sreza(dict(G7d=0.3))
    Ds = {c: {k: v.rename(columns={"f_G7d": "f_gib"}) for k, v in D.items()} for c in CEPI}
    assert SK.soedinit(Ds)[("full", 1)][[f"f_{c}" for c in CEPI]].notna().all().all()
    bad = {**Ds, "S18r": {k: v.assign(rv=v["rv"] * 1.01) for k, v in Ds["S18r"].items()}}
    with pytest.raises(ValueError):
        SK.soedinit(bad)
    short = {**Ds, "G18r": {k: v.iloc[:-1] for k, v in Ds["G18r"].items()}}
    with pytest.raises(ValueError):
        SK.soedinit(short)


# ---- настоящие ряды ---------------------------------------------------------------------------------------------------------------------------
TABL = REPO / "docs/plany/gibrid/paket/SRAVNENIE_K18.csv"
DATA = REPO / "data/regen/gl3v_gibrid"


def ryad(c: str, h: int) -> pd.DataFrame:
    return pd.read_parquet(SK.KATALOGI[c] / f"{c}_full_h{h}.parquet")


@pytest.mark.skipif(not TABL.exists() or not (DATA / "krug_18/a/S18r_full_h1.parquet").exists(), reason="нет таблицы сравнения или рядов в копии")
def test_chislo_bumag_i_raznost_iz_faylov_ryadov_sovpadayut_s_tablicej():
    t = pd.read_csv(TABL)
    for h in GOR:
        q = {}
        for c in CEPI:
            R = ryad(c, h)
            r = R["rv"] / R["f"]
            q[c] = (r - np.log(r) - 1).groupby(R["ticker"]).mean()
        for a, b in PARY:
            x = t[(t["razdel"] == "po_bumagam_chislo") & (t["period"] == "2017–2025") & (t["h"] == h) & (t["klyuch"] == SK.para(a, b))].iloc[0]
            assert int(x["chislo_luchshe"]) == int((q[a] < q[b]).sum()) and int(x["chislo_huzhe"]) == int((q[a] > q[b]).sum())
            r_ = t[(t["razdel"] == "shest_chisel") & (t["period"] == "2017–2025") & (t["h"] == h)].iloc[0]
            assert r_[f"raznost_{a}_{b}"] == pytest.approx(float(q[a].mean() - q[b].mean()), abs=1e-12)
