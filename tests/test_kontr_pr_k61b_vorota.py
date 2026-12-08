"""K61b: вариант-сборка с ключом `ispolnenie` проходит ворота (синтетика, как `test_kontr_pr_k29_vorota`): таблицы ворот равны прямому счёту, хэш сборки зависит от ключа.
Сценарии ворот считают сборку через `pokazateli_schet.schitat_variant` → `sborka_schet.schitat`, исполнение члена берётся там; в `vorota*.py` правок нет."""
import os
from dataclasses import replace

import pandas as pd
import pytest

import kontr_pr_k29 as K
import kontr_pr_sint as S
import test_kontr_pr_k29_vorota as V
from test_kontr_pr_k29_vorota import sreda  # noqa: F401  (фикстура среды ворот)
from moex_volatility.kontr.pravila import dannye_tf, krug, pokazateli_schet as ps, sborka_zagruzka as sz, vorota

ISP = {"d1": "zakrytie_t", "r1": "otkrytie_t1"}


def _sostav_s_klyuchom():
    s1 = [{**K.chlen("d1", "S1"), "ispolnenie": ISP["d1"]}, {**K.chlen("r1", "S1", 2.0), "ispolnenie": ISP["r1"]}]
    return [K.karta("d1"), K.karta("r1"), K.sborka(V.VID, s1)]


@pytest.fixture
def sreda_isp(monkeypatch, request):
    monkeypatch.setattr(V, "_sostav", _sostav_s_klyuchom)
    return request.getfixturevalue("sreda")


def test_vorota_schitayut_sborku_s_ispolneniem_chlena_kak_pryamoj_schet(sreda_isp):
    s = sreda_isp
    os.environ.pop(dannye_tf.TOKEN_ENV, None)
    rez = vorota.zapusk(V.VID, s["out"], istochnik=s["ist"], varianty_dir=s["var"], stavka_fn=S.stavka_const, sobytiya_tablica=s["sob"])
    assert set(rez) == {0, 1}
    sb = sz.zagruzit(s["var"] / f"{V.VID}.json")
    assert [c.ispolnenie for c in sb.S1] == ["zakrytie_t", "otkrytie_t1"]
    b10 = {tk: dannye_tf.agregirovat(df, "10m") for tk, df in s["b10"].items()}
    ist = krug.istochnik(lambda tf: b10, lambda tf: s["ind"], dannye_tf.VOROTA_KONEC, s["sob"])
    pryamo = ps.schitat_variant(ist, replace(sb, dividendy=True), ps.VOROTA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
    tt = pd.read_csv(s["out"] / f"VOROTA_{V.VID}.csv", dtype={"hesh_varianta": str})
    assert (tt["hesh_varianta"] == sz.hesh(replace(sb, dividendy=True))[:16]).all()
    for e, isp in ((0, "zakrytie_t"), (1, "otkrytie_t1")):
        r = tt[(tt["srez"] == "osnovnoj") & (tt["ispolnenie"] == isp)].iloc[0]
        for sid in ("S1", "S2"):
            assert r[f"sdelok_vsego_{sid}"] == pytest.approx(getattr(pryamo[e], sid).sdelki[:, 4].sum())
    # S1 имеет ключи, S2 — нет: у S1 оба столбца равны по сделкам, у S2 (без ключей) — нет
    a, b = (tt[(tt["srez"] == "osnovnoj") & (tt["ispolnenie"] == i)].iloc[0] for i in ("zakrytie_t", "otkrytie_t1"))
    assert a["sdelok_vsego_S1"] == pytest.approx(b["sdelok_vsego_S1"])
    assert a["S1_sharpe_izbytochnyj"] == pytest.approx(b["S1_sharpe_izbytochnyj"], rel=1e-10)
    assert (s["out"] / f"VOROTA_{V.VID}_sborka.csv").exists()
