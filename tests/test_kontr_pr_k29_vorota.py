"""K29, G5: хэш и замок сборки; сценарий ворот открывает сборку как один вариант (одна строка реестра), повтор запрещён; `VOROTA_<id>_sborka.csv`. Синтетика во временном
каталоге (10-минутные бары, подменные каталог данных, реестр и `VERIFY`); настоящие данные ворот и реестр не читаются."""
import json
import os
import subprocess
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import kontr_pr_k29 as K
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import dannye_tf, krug, pokazateli_schet as ps, sborka_zagruzka as sz, variant, vorota
from test_kontr_pr_vorota import DANNYE, KOD, napisat_verify, sobytiya_sint

VID = "sbv"


def _sostav():
    return [K.karta("d1"), K.karta("w1"), K.karta("r1"), K.sborka(VID, [K.chlen("d1", "S1"), K.chlen("w1", "S1", 0.5), K.chlen("r1", "S1", 2.0)])]


@pytest.fixture
def sreda(tmp_path):
    doc, kat, var = tmp_path / "doc", tmp_path / "kat", tmp_path / "var"
    for d in (doc, kat, var):
        d.mkdir()
    (kat / "vorota").mkdir()
    b10 = S.bary_10m(100, 5, start="2025-09-01")
    pd.concat([dannye_tf.agregirovat(df, "10m").assign(ticker=t) for t, df in b10.items()], ignore_index=True).to_parquet(kat / "vorota" / "bars_10m.parquet")
    ind = S.indeks_iz_10m(b10)["10m"]
    ind.assign(ticker="IMOEX").to_parquet(kat / "vorota" / "indeks_10m.parquet")
    subprocess.run(["git", "init", "-q"], cwd=doc, check=True)
    (doc / "KARTOCHKA_9.md").write_text(f"Карточка круга 9\nВарианты: {VID}\n", encoding="utf-8")
    subprocess.run(["git", "add", "KARTOCHKA_9.md"], cwd=doc, check=True)
    K.napisat(var, *_sostav())
    napisat_verify(doc, VID, var / f"{VID}.json")
    (doc / f"VERIFY_{VID}.md").write_text((doc / f"VERIFY_{VID}.md").read_text(encoding="utf-8").replace(
        dannye_tf.hash_fajla(var / f"{VID}.json"), sz.hesh_json(var / f"{VID}.json")), encoding="utf-8")      # замок сборки — хэш сборки и членов
    reestr = tmp_path / "VOROTA_REESTR.csv"
    ist = vorota.realnyj_istochnik(katalog=kat, reestr=reestr, doc=doc, kod=KOD, dannye_=DANNYE)
    sob = sobytiya_sint(start="2025-09-01", n=100, s="2025-09-15", dlina=70, shag=20)
    return dict(doc=doc, var=var, reestr=reestr, ist=ist, out=tmp_path / "out", b10=b10, ind=ind, sob=sob)


def _zapusk(s):
    os.environ.pop(dannye_tf.TOKEN_ENV, None)
    return vorota.zapusk(VID, s["out"], istochnik=s["ist"], varianty_dir=s["var"], stavka_fn=S.stavka_const, sobytiya_tablica=s["sob"])


def test_vorota_otkryvayut_sborku_odin_raz_i_pishut_tablicy(sreda):
    s = sreda
    rez = _zapusk(s)
    assert set(rez) == {0, 1} and os.environ.get(dannye_tf.TOKEN_ENV) is None
    assert list(pd.read_csv(s["reestr"])["variant"]) == [VID]                                  # одна строка реестра
    t = pd.read_csv(s["out"] / f"VOROTA_{VID}.csv")
    assert list(t["srez"]) == ["osnovnoj"] * 2 + ["2022_2025"] * 2 + ["2026_01_02"] * 2
    sb = sz.zagruzit(s["var"] / f"{VID}.json")
    b10 = {tk: dannye_tf.agregirovat(df, "10m") for tk, df in s["b10"].items()}
    ist = krug.istochnik(lambda tf: b10, lambda tf: s["ind"], dannye_tf.VOROTA_KONEC, s["sob"])
    for suf, div in (("", True), ("_bezdiv", False)):
        pryamo = ps.schitat_variant(ist, replace(sb, dividendy=div), ps.VOROTA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
        tt = pd.read_csv(s["out"] / f"VOROTA_{VID}{suf}.csv", dtype={"hesh_varianta": str})
        assert (tt["hesh_varianta"] == sz.hesh(replace(sb, dividendy=div))[:16]).all()
        for e, isp in ((0, "zakrytie_t"), (1, "otkrytie_t1")):
            r = tt[(tt["srez"] == "osnovnoj") & (tt["ispolnenie"] == isp)].iloc[0]
            for sid in ("S1", "S2"):
                assert r[f"{sid}_sharpe_izbytochnyj"] == pytest.approx(getattr(pryamo[e], sid).shest["sharpe_izbytochnyj"], rel=1e-8)
                assert r[f"sdelok_vsego_{sid}"] == pytest.approx(getattr(pryamo[e], sid).sdelki[:, 4].sum()) and r[f"sdelok_vsego_{sid}"] > 3
    tab = pd.read_csv(s["out"] / f"VOROTA_{VID}_sborka.csv")
    assert list(tab.columns) == ["variant", "ispolnenie", "srez", "opredelenie", "strategiya", "tip", "chlen_a", "chlen_b", "znachenie"]
    assert set(tab["srez"]) == {"osnovnoj", "2022_2025"} and set(tab["opredelenie"]) == {"s_dividendami", "bez_dividendov"}
    assert len(tab) == 2 * 2 * 2 * 2 * (2 + 3 + 3)
    assert tab[tab["tip"].isin(["max_poziciya", "srednyaya_poziciya"])]["znachenie"].notna().all()          # у члена без сделок в коротком срезе корреляция/Шарп — NaN (ряд постоянен)
    assert (s["out"] / f"VOROTA_{VID}_momenty.csv").exists()
    with pytest.raises(PermissionError, match="уже есть в реестре"):
        _zapusk(s)                                                                             # повтор запрещён
    assert len(pd.read_csv(s["reestr"])) == 1


def test_pravka_json_chlena_menyaet_hesh_sborki_i_zamok_otkazyvaet(sreda):
    s = sreda
    sb0 = sz.zagruzit(s["var"] / f"{VID}.json")
    h0, j0 = sz.hesh(sb0), sz.hesh_json(s["var"] / f"{VID}.json")
    d = K.karta("w1")
    d["S1"]["vhod"]["okno"] += 1                                                               # правка JSON члена; JSON самой сборки не тронут
    K.napisat(s["var"], d)
    sb1 = sz.zagruzit(s["var"] / f"{VID}.json")
    assert sz.hesh(sb1) != h0 and sz.hesh_json(s["var"] / f"{VID}.json") != j0
    with pytest.raises(vorota.Otkaz, match="sha_varianta_json"):
        _zapusk(s)                                                                             # замок: проверка записана до правки члена
    assert not s["reestr"].exists() or len(pd.read_csv(s["reestr"])) == 0


def test_hesh_sborki_zavisit_ot_vesov_sostava_i_strategij_i_ne_ot_opisaniya(tmp_path):
    var = K.napisat(tmp_path / "v", K.karta("d1"), K.karta("w1"))
    baza = K.sborka("sb", [K.chlen("d1", "S1"), K.chlen("w1", "S1", 0.5)])
    h = lambda d: (K.napisat(var, d), sz.hesh(sz.zagruzit(var / f"{d['id']}.json")))[1]
    h0 = h(baza)
    ves = json.loads(json.dumps(baza))
    ves["sborka"]["S1"][1]["ves"] = 0.6
    sostav = json.loads(json.dumps(baza))
    sostav["sborka"]["S1"][1]["variant"] = "d1"
    sostav["sborka"]["S1"][1]["strategiya"] = "S2"
    strat = json.loads(json.dumps(baza))
    strat["sborka"]["S2"][0]["strategiya"] = "S1"
    opis = {**json.loads(json.dumps(baza)), "opisanie": "другое описание"}
    assert len({h0, h(ves), h(sostav), h(strat)}) == 4 and h(opis) == h0
    assert len(h0) == 64 and h0 != sz.hesh(sz.zagruzit(var / "d1.json"))


def test_hesh_json_obychnogo_varianta_ravn_hehshu_fajla(tmp_path):
    var = K.napisat(tmp_path / "v", K.karta("d1"))
    assert sz.hesh_json(var / "d1.json") == dannye_tf.hash_fajla(var / "d1.json")


def test_zamok_vidit_pravku_fajla_chlena_dazhe_bez_izmeneniya_pravil(tmp_path):
    var = K.napisat(tmp_path / "v", K.karta("d1"), K.sborka("sb", [K.chlen("d1", "S1")]))
    a, h = sz.hesh_json(var / "sb.json"), sz.hesh(sz.zagruzit(var / "sb.json"))
    (var / "d1.json").write_text(json.dumps(K.karta("d1")), encoding="utf-8")                  # другой отступ: файл члена другой, правила и `variant.hesh` те же
    assert sz.hesh_json(var / "sb.json") != a and sz.hesh(sz.zagruzit(var / "sb.json")) == h
