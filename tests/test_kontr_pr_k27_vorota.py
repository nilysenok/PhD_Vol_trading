"""K27, G10: сценарий ворот (`vorota.zapusk`) на синтетике (parquet во временном каталоге, не настоящие данные) и круг (`krug.schitat_kartochku`) с блоком `razryv_div` дают те же числа,
что прямой расчёт `schitat_variant` тем же кодом (оба определения, оба исполнения, S1 `uroven` + S2 `srednyaya`). Выплаты — таблица тестов (3 руб. раз в 25 баров у всех бумаг); настоящие данные
ворот не читаются, реестр настоящий не трогается."""
import dataclasses
import json
import subprocess

import numpy as np
import pandas as pd
import pytest

import kontr_pr_k27 as K
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import dannye_tf, krug, pokazateli_schet as ps, signaly, variant, vorota
from test_kontr_pr_k19_vorota import DANNYE, KOD, _parquet, sobytiya

VID = "kk27"
SLUCHAI = {
    "uroven_srednyaya": (K.rd("uroven", min_razryv=-1.0), K.rd("srednyaya", okno=5, min_razryv=-1.0), {}, 20),
    "sdvig_rynok_trend": (K.rd("uroven", sdvig=2, min_dolya=0.0, min_razryv=-5.0, cel=0.5), K.rd("srednyaya", sdvig=1, okno=10, min_razryv=-5.0),
                          {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 20}, "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 20}}, 10),
}


def kartochka(sluchaj):
    r1, r2, fil, mb = sluchaj
    d = {"tf_signala": "1d", "tf_vhoda": "1d", "napravleniya": "dlinnye", "vyhod": {"srednyaya": {"tip": "net"}, "max_bar": mb}, **fil}
    return {"S1": {**d, "razryv_div": r1}, "S2": {**d, "razryv_div": r2}, "den": "fajl"}


def sreda(tmp_path, kart):
    doc, kat, var = tmp_path / "doc", tmp_path / "kat", tmp_path / "var"
    for d in (doc, kat, var):
        d.mkdir()
    _parquet(kat)
    subprocess.run(["git", "init", "-q"], cwd=doc, check=True)
    (doc / "KARTOCHKA_9.md").write_text(f"Карточка круга 9\nВарианты: {VID}\n", encoding="utf-8")
    subprocess.run(["git", "add", "KARTOCHKA_9.md"], cwd=doc, check=True)
    (var / f"{VID}.json").write_text(json.dumps({"id": VID, **kart}), encoding="utf-8")
    (doc / f"VERIFY_{VID}.md").write_text("\n".join(["Проверка", f"sha_koda: {KOD}", f"sha_dannyh: {DANNYE}",
                                                     f"sha_varianta_json: {dannye_tf.hash_fajla(var / f'{VID}.json')}",
                                                     "ВЕРДИКТ: подтверждено"]) + "\n", encoding="utf-8")
    ist = vorota.realnyj_istochnik(katalog=kat, reestr=tmp_path / "VOROTA_REESTR.csv", doc=doc, kod=KOD, dannye_=DANNYE)
    return dict(var=var, ist=ist, out=tmp_path / "out", reestr=tmp_path / "VOROTA_REESTR.csv")


@pytest.mark.parametrize("imya", sorted(SLUCHAI))
def test_vorota_na_sinteticheskih_dannyh_dayut_chisla_pryamogo_rascheta(tmp_path, imya):
    s = sreda(tmp_path, kartochka(SLUCHAI[imya]))
    rez = vorota.zapusk(VID, s["out"], istochnik=s["ist"], varianty_dir=s["var"], stavka_fn=S.stavka_const, sobytiya_tablica=sobytiya())
    v = variant.zagruzit(s["var"] / f"{VID}.json")
    assert v.S1.razryv_div is not None and v.S2.razryv_div.vyhod == "srednyaya"
    ist = signaly.Istochnik(lambda tf: S.bary_1d(3000, 5, start="2015-01-05"), lambda tf: S.indeks_1d(3000, start="2015-01-05"), sobytiya())
    for suf, div in (("", True), ("_bezdiv", False)):
        pryamo = ps.schitat_variant(ist, dataclasses.replace(v, dividendy=div), ps.VOROTA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
        t = pd.read_csv(s["out"] / f"VOROTA_{VID}{suf}.csv")
        t = t[t["srez"] == "osnovnoj"]
        for e, isp in ((0, "zakrytie_t"), (1, "otkrytie_t1")):
            r = t[t["ispolnenie"] == isp].iloc[0]
            for sid in ("S1", "S2"):
                assert r[f"{sid}_sharpe_izbytochnyj"] == pytest.approx(getattr(pryamo[e], sid).shest["sharpe_izbytochnyj"], rel=1e-8)
                assert r[f"sdelok_vsego_{sid}"] == len(getattr(pryamo[e], sid).sdelki) > 5
    assert set(rez) == {0, 1} and len(pd.read_csv(s["reestr"])) == 1


def sobytiya_razrabotki():
    """Выплата 3 руб. раз в 25 баров (2015–2019) у всех бумаг — внутри разработки."""
    daty = pd.bdate_range("2014-06-02", periods=1500)
    return {t: [(np.datetime64(daty[i], "D"), 3.0) for i in range(250, 1300, 25)] for t in variant.BUMAGI}


@pytest.mark.parametrize("imya", sorted(SLUCHAI))
def test_krug_schitaet_razryv_div_tem_zhe_kodom(tmp_path, imya):
    var = tmp_path / "var"
    var.mkdir()
    (var / f"{VID}.json").write_text(json.dumps({"id": VID, **kartochka(SLUCHAI[imya]), "dividendy": True}), encoding="utf-8")
    (var / "KARTOCHKA_9.json").write_text(json.dumps({"karta": 9, "varianty": [VID], "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}), encoding="utf-8")
    ist = krug.istochnik(lambda tf: S.bary_1d(1500, 5, start="2014-06-02"), lambda tf: S.indeks_1d(1500, start="2014-06-02"), sobytiya_tablica=sobytiya_razrabotki())
    (v, rez), = krug.schitat_kartochku(9, var, tmp_path / "o", ist=ist, stavka_fn=S.stavka_const, log=lambda *a: None)
    pryamo = ps.schitat_variant(ist, v, ps.RAZRABOTKA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
    for e in (0, 1):
        for sid in ("S1", "S2"):
            assert getattr(rez[e], sid).shest["sharpe_izbytochnyj"] == pytest.approx(getattr(pryamo[e], sid).shest["sharpe_izbytochnyj"], rel=1e-9)
            assert getattr(rez[e], sid).sdelki.shape[0] > 10
    t = pd.read_csv(tmp_path / "o" / "KRUG_9.csv")
    assert len(t) == 2 and (t["hesh_varianta"] == variant.hesh(dataclasses.replace(v, dividendy=True))[:16]).all()
