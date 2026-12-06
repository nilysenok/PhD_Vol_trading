"""K24, G8: сценарий ворот (`vorota.zapusk`) на синтетике (parquet во временном каталоге, не настоящие данные) с `tf_signala = 1w` даёт те же числа, что прямой расчёт
`schitat_variant` тем же кодом; круг (`krug.schitat_kartochku`) — тот же код, в том числе `otbor.n_sil`, фильтры рынка и тренда, выход только по времени, обе стороны.
Настоящие данные ворот не читаются, настоящий реестр не трогается."""
import dataclasses
import json

import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import krug, pokazateli_schet as ps, signaly, variant, vorota
from test_kontr_pr_k19_vorota import sobytiya
from test_kontr_pr_k21_vorota import VID, sreda

ZAKR = {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 10}
BAZ = {"tf_signala": "1w", "tf_vhoda": "1d", "vhod": {"okno": 8, "porog": 1.0}, "vyhod": ZAKR}
SLUCHAI = {
    "bez_filtra": {**BAZ, "napravleniya": "dlinnye"},
    "rynok": {**BAZ, "napravleniya": "dlinnye", "rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 50}},
    "trend_s2_peresechenie": {**BAZ, "vyhod": {"srednyaya": {"tip": "peresechenie"}, "max_bar": 5}},
    "tolko_vremya": {**BAZ, "vyhod": {"srednyaya": {"tip": "net"}, "max_bar": 10}},
    "obe": BAZ,
}


@pytest.mark.parametrize("imya", sorted(SLUCHAI))
def test_vorota_na_sinteticheskih_dannyh_dayut_chisla_pryamogo_rascheta(tmp_path, imya):
    s = sreda(tmp_path, SLUCHAI[imya])
    rez = vorota.zapusk(VID, s["out"], istochnik=s["ist"], varianty_dir=s["var"], stavka_fn=S.stavka_const, sobytiya_tablica=sobytiya())
    v = variant.zagruzit(s["var"] / f"{VID}.json")
    assert v.S1.tf_signala == "1w"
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
    assert set(rez) == {0, 1} and (osn["sdelok_vsego_S1"] > 0).all() and len(pd.read_csv(s["reestr"])) == 1


def _krug(tmp_path, d, imya):
    var = tmp_path / f"var_{imya}"
    var.mkdir()
    (var / f"{VID}.json").write_text(json.dumps({"id": VID, **d, "dividendy": True}), encoding="utf-8")
    (var / "KARTOCHKA_9.json").write_text(json.dumps({"karta": 9, "varianty": [VID], "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}), encoding="utf-8")
    b = S.bary_1d(1500, 5, start="2014-06-02")
    ist = signaly.Istochnik(lambda tf: b, lambda tf: S.indeks_1d(1500, start="2014-06-02"), {t: [] for t in variant.BUMAGI})
    (v, rez), = krug.schitat_kartochku(9, var, tmp_path / f"o_{imya}", ist=ist, stavka_fn=S.stavka_const, log=lambda *a: None)
    return ist, v, rez


@pytest.mark.parametrize("imya", ["bez_filtra", "rynok", "tolko_vremya", "obe"])
def test_krug_schitaet_nedelnyj_signal_tem_zhe_kodom(tmp_path, imya):
    ist, v, rez = _krug(tmp_path, {"S1": SLUCHAI[imya], "S2": SLUCHAI[imya]}, imya)
    pryamo = ps.schitat_variant(ist, v, ps.RAZRABOTKA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
    for e in (0, 1):
        assert rez[e].S1.shest["sharpe_izbytochnyj"] == pytest.approx(pryamo[e].S1.shest["sharpe_izbytochnyj"], rel=1e-9)
        assert rez[e].S1.sdelki.shape[0] > 10
    assert (tmp_path / f"o_{imya}" / "KRUG_9.csv").exists()


def test_krug_n_sil_po_nedelnoj_sile(tmp_path):
    n_sil = {**BAZ, "otbor": {"n_sil": 3}}
    ist, v, rez = _krug(tmp_path, {"S1": n_sil, "S2": n_sil}, "nsil")
    pryamo = ps.schitat_variant(ist, v, ps.RAZRABOTKA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
    bez = _krug(tmp_path, {"S1": BAZ, "S2": BAZ}, "bez")[2]
    assert v.S1.otbor.n_sil == 3 and rez[0].S1.shest["sharpe_izbytochnyj"] == pytest.approx(pryamo[0].S1.shest["sharpe_izbytochnyj"], rel=1e-9)
    assert rez[0].S1.sdelki.shape[0] < bez[0].S1.sdelki.shape[0]            # отбор N действительно ограничивает входы
