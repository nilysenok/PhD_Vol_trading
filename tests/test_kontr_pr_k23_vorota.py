"""K23, G7: сценарий ворот (`vorota.zapusk`) на синтетике (parquet во временном каталоге, не настоящие данные) с новыми базами и группировкой `vse` даёт те же числа,
что прямой расчёт `schitat_variant` тем же кодом; круг (`krug.schitat_kartochku`) — тот же код, в том числе `otbor.n_sil` и `ansambl` по `vhod.beta_okno`.
Настоящие данные ворот не читаются, настоящий реестр не трогается."""
import dataclasses
import json

import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import krug, pokazateli_schet as ps, signaly, variant, vorota
from test_kontr_pr_k19_vorota import sobytiya
from test_kontr_pr_k21_vorota import NET, VID, ZAKR, sreda

SLUCHAI = {
    "beta_otrasli": {"vhod": {"okno": 20, "porog": 1.5, "baza": "ostatok_beta_gruppy", "gruppy": "otrasli", "beta_okno": 100}, "vyhod": ZAKR},
    "beta_vse": {"vhod": {"okno": 20, "porog": 1.5, "baza": "ostatok_beta_gruppy", "gruppy": "vse", "beta_okno": 100}, "vyhod": ZAKR, "napravleniya": "dlinnye"},
    "dva": {"vhod": {"okno": 20, "porog": 1.5, "baza": "ostatok_dva", "gruppy": "otrasli", "beta_okno": 100}, "vyhod": ZAKR},
    "korzina": {"vhod": {"okno": 20, "porog": 1.5, "baza": "otnositelno_gruppy", "gruppy": "vse"}, "vyhod": ZAKR},
}


@pytest.mark.parametrize("imya", sorted(SLUCHAI))
def test_vorota_na_sinteticheskih_dannyh_dayut_chisla_pryamogo_rascheta(tmp_path, imya):
    s = sreda(tmp_path, SLUCHAI[imya])
    rez = vorota.zapusk(VID, s["out"], istochnik=s["ist"], varianty_dir=s["var"], stavka_fn=S.stavka_const, sobytiya_tablica=sobytiya())
    v = variant.zagruzit(s["var"] / f"{VID}.json")
    ist = signaly.Istochnik(lambda tf: S.bary_1d(3000, 5, start="2015-01-05"), lambda tf: S.indeks_1d(3000, start="2015-01-05"), sobytiya())
    for suf, div in (("", True), ("_bezdiv", False)):
        pryamo = ps.schitat_variant(ist, dataclasses.replace(v, dividendy=div), ps.VOROTA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
        t = pd.read_csv(s["out"] / f"VOROTA_{VID}{suf}.csv")
        t = t[t["srez"] == "osnovnoj"]
        for e, isp in ((0, "zakrytie_t"), (1, "otkrytie_t1")):
            r = t[t["ispolnenie"] == isp].iloc[0]
            for sid in ("S1", "S2"):
                assert r[f"{sid}_sharpe_izbytochnyj"] == pytest.approx(getattr(pryamo[e], sid).shest["sharpe_izbytochnyj"], rel=1e-8)
    osn = pd.read_csv(s["out"] / f"VOROTA_{VID}.csv")
    osn = osn[osn["srez"] == "osnovnoj"]
    assert set(rez) == {0, 1} and (osn["sdelok_vsego_S1"] > 0).all() and len(pd.read_csv(s["reestr"])) == 1       # содержательно: сделки есть


def _krug(tmp_path, d, imya):
    var = tmp_path / f"var_{imya}"
    var.mkdir()
    (var / f"{VID}.json").write_text(json.dumps({"id": VID, **d, "dividendy": True}), encoding="utf-8")
    (var / "KARTOCHKA_9.json").write_text(json.dumps({"karta": 9, "varianty": [VID], "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}), encoding="utf-8")
    b = S.bary_1d(1500, 5, start="2014-06-02")
    ist = signaly.Istochnik(lambda tf: b, lambda tf: S.indeks_1d(1500, start="2014-06-02"), {t: [] for t in variant.BUMAGI})
    (v, rez), = krug.schitat_kartochku(9, var, tmp_path / f"o_{imya}", ist=ist, stavka_fn=S.stavka_const, log=lambda *a: None)
    return ist, v, rez


@pytest.mark.parametrize("imya", ["beta_otrasli", "dva", "korzina", "beta_vse"])
def test_krug_schitaet_novuyu_bazu_tem_zhe_kodom(tmp_path, imya):
    ist, v, rez = _krug(tmp_path, {"S1": SLUCHAI[imya], "S2": SLUCHAI[imya]}, imya)
    pryamo = ps.schitat_variant(ist, v, ps.RAZRABOTKA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
    for e in (0, 1):
        assert rez[e].S1.shest["sharpe_izbytochnyj"] == pytest.approx(pryamo[e].S1.shest["sharpe_izbytochnyj"], rel=1e-9)
    assert (tmp_path / f"o_{imya}" / "KRUG_9.csv").exists()


def test_krug_n_sil_i_ansambl_po_beta_oknu_novyh_baz(tmp_path):
    n_sil = {**SLUCHAI["dva"], "otbor": {"n_sil": 3}}
    ist, v, rez = _krug(tmp_path, {"S1": n_sil, "S2": n_sil}, "nsil")
    pryamo = ps.schitat_variant(ist, v, ps.RAZRABOTKA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
    assert v.S1.otbor.n_sil == 3 and rez[0].S1.shest["sharpe_izbytochnyj"] == pytest.approx(pryamo[0].S1.shest["sharpe_izbytochnyj"], rel=1e-9)
    for baza in ("dva", "beta_otrasli"):
        a = {**SLUCHAI[baza], "ansambl": {"vhod.beta_okno": [60, 100]}}
        ist, v, rez = _krug(tmp_path, {"S1": a, "S2": a}, f"ans_{baza}")
        assert v.S1.ansambl == {"vhod.beta_okno": [60, 100]}
        pryamo = ps.schitat_variant(ist, v, ps.RAZRABOTKA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
        assert rez[0].S1.shest["sharpe_izbytochnyj"] == pytest.approx(pryamo[0].S1.shest["sharpe_izbytochnyj"], rel=1e-9)
        assert len(variant.chleny(v.S1)) == 2
