"""K21: сценарий ворот (`vorota.zapusk`) на синтетике (parquet во временном каталоге, не настоящие данные) с новой базой даёт те же числа, что прямой расчёт
`schitat_variant` тем же кодом; тот же код — в круге (`krug.schitat_kartochku`). Настоящие данные ворот не читаются, реестр настоящий не трогается."""
import dataclasses
import json
import subprocess

import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import dannye_tf, krug, pokazateli_schet as ps, signaly, variant, vorota
from test_kontr_pr_k19_vorota import DANNYE, KOD, _parquet, sobytiya

VID = "kk21"
ZAKR = {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 5}
NET = {"srednyaya": {"tip": "net"}, "max_bar": 3}
SLUCHAI = {
    "beta": {"vhod": {"okno": 20, "porog": 1.5, "baza": "ostatok_beta", "beta_okno": 100}, "vyhod": ZAKR},
    "otrasli": {"vhod": {"okno": 20, "porog": 1.5, "baza": "otnositelno_gruppy", "gruppy": "otrasli"}, "vyhod": ZAKR, "napravleniya": "dlinnye"},
    "pary": {"vhod": {"okno": 20, "porog": 1.5, "baza": "otnositelno_gruppy", "gruppy": "pary"}, "vyhod": ZAKR},
    "padenie": {"vhod": {"okno": 40, "porog": 2.0, "baza": "dohodnost"}, "vyhod": NET, "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 50}},
    "otn_cena_z": {"vhod": {"okno": 20, "porog": 1.0, "baza": "otnositelno_indeksa"}, "vyhod": ZAKR, "dop": {"cena_z": {"okno": 20, "porog": 0.5}}},
}


def sreda(tmp_path, kartochka):
    doc, kat, var = tmp_path / "doc", tmp_path / "kat", tmp_path / "var"
    for d in (doc, kat, var):
        d.mkdir()
    _parquet(kat)
    subprocess.run(["git", "init", "-q"], cwd=doc, check=True)
    (doc / "KARTOCHKA_9.md").write_text(f"Карточка круга 9\nВарианты: {VID}\n", encoding="utf-8")
    subprocess.run(["git", "add", "KARTOCHKA_9.md"], cwd=doc, check=True)
    (var / f"{VID}.json").write_text(json.dumps({"id": VID, "S1": kartochka, "S2": kartochka}), encoding="utf-8")
    (doc / f"VERIFY_{VID}.md").write_text("\n".join(["Проверка", f"sha_koda: {KOD}", f"sha_dannyh: {DANNYE}",
                                                     f"sha_varianta_json: {dannye_tf.hash_fajla(var / f'{VID}.json')}",
                                                     "ВЕРДИКТ: подтверждено"]) + "\n", encoding="utf-8")
    ist = vorota.realnyj_istochnik(katalog=kat, reestr=tmp_path / "VOROTA_REESTR.csv", doc=doc, kod=KOD, dannye_=DANNYE)
    return dict(var=var, ist=ist, out=tmp_path / "out", reestr=tmp_path / "VOROTA_REESTR.csv")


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


def test_krug_schitaet_novuyu_bazu_tem_zhe_kodom(tmp_path):
    """Круг (`schitat_kartochku`) и прямой расчёт дают те же числа для варианта с новой базой на синтетике (разработка 2015–2021 на 1d-мире)."""
    var = tmp_path / "var"
    var.mkdir()
    (var / f"{VID}.json").write_text(json.dumps({"id": VID, "S1": SLUCHAI["beta"], "S2": SLUCHAI["beta"], "dividendy": True}), encoding="utf-8")
    (var / "KARTOCHKA_9.json").write_text(json.dumps({"karta": 9, "varianty": [VID], "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}), encoding="utf-8")
    b = S.bary_1d(1500, 5, start="2014-06-02")
    ist = signaly.Istochnik(lambda tf: b, lambda tf: S.indeks_1d(1500, start="2014-06-02"), {t: [] for t in variant.BUMAGI})
    itog = krug.schitat_kartochku(9, var, tmp_path / "o", ist=ist, stavka_fn=S.stavka_const, log=lambda *a: None)
    (v, rez), = itog
    pryamo = ps.schitat_variant(ist, v, ps.RAZRABOTKA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
    for e in (0, 1):
        assert rez[e].S1.shest["sharpe_izbytochnyj"] == pytest.approx(pryamo[e].S1.shest["sharpe_izbytochnyj"], rel=1e-9)
    assert (tmp_path / "o" / "KRUG_9.csv").exists()
