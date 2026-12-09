"""Круг 19, части А и Б (Z42, К22): настоящие данные ступени `pervyj` — состав наборов Др (прежний 68, расширенный 73, жёсткий 78), одна рекомендация — один раз, p̂ на дату по известному на дату, пятый проход фактов; ступень `vtoroj` на временном каталоге того же формата;
запись ступеней (вторая не стирает первую); записанные таблицы: покрытие h22 ≥ 95 %, строки блоков отчёта ≤ 60 знаков, реестры согласованы с общим сводом."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import div_fakty5 as F5, krug19_ab as K, krug19_ab_otchet as O, krug19_ab_tabl as T, pravila_dr as DR, svod_reestrov as SV

OUT = T.OUT_T
TS = pd.Timestamp


@pytest.fixture(scope="module")
def k5():
    return K.kontekst19("pervyj", False)["k5"]


@pytest.fixture(scope="module")
def nab(k5):
    return K.nabory(k5)


def test_sostav_naborov_68_73_78_i_pyat_dobavlennyh_rekomendacij(nab):
    assert (len(nab["p"]), len(nab["r"]), len(nab["zh"])) == (68, 73, 78)
    novye = nab["r"].merge(nab["p"][["ticker", "R", "dps"]], on=["ticker", "R", "dps"], how="left", indicator=True).query("_merge == 'left_only'")
    assert sorted(zip(novye["ticker"], novye["rek_publ"].dt.strftime("%Y-%m-%d"))) == [("PHOR", "2024-11-07"), ("PHOR", "2025-02-13"), ("PHOR", "2025-03-19"), ("PHOR", "2025-05-15"), ("PHOR", "2025-08-07")]
    assert nab["p"]["utv"].all() and int((~nab["r"]["utv"]).sum()) == 5  # прежний набор — только утверждённые; в расширенном пять неутверждённых


def test_odna_rekomendaciya_odin_raz_net_dvojnogo_scheta(nab):
    for k in ("r", "zh"):
        e = nab[k]
        assert not e.duplicated(["ticker", "rek_publ"]).any()
        assert not e.duplicated(["ticker", "R", "dps", "rek_reestr"]).any()
    e = nab["r"][nab["r"]["ticker"] == "PHOR"]
    # SBER 2020 и PHOR 2024–2025: заменённая или перенесённая рекомендация не считается дважды с выплаченным событием — слагаемое кончается не позже даты известности выплаченного события
    d = e[e["rek_publ"] == TS("2025-03-19")].iloc[0]
    assert d["X"] == TS("2025-05-30") and d["X"] <= d["gap"]  # по рекомендации 19.03 решение известно с 30.05 (не 03.06 — дата первого исхода выплаченного события)


def test_vse_rekomendacii_rasshirennogo_nabora_izvestny_do_dnya_gepa_i_s_chislom(nab):
    e = nab["r"]
    assert (e["R"] <= e["gap"]).all() and (e["dps"] > 0).all() and e["R"].notna().all()


def test_phat_vo_vremeni_po_izvestnomu_na_datu(nab):
    for k in ("p", "r"):
        e = nab[k]
        d = [TS(x) for x in ("2017-01-31", "2022-12-31", "2025-12-31")]
        p, n, a = DR.phat(e, d)
        np.testing.assert_allclose(p, (a + 1) / (n + 2))
        assert n[0] == 0 and p[0] == 0.5  # до первого известного исхода — 1/2
        assert n[2] <= len(e)
    pr, _, _ = DR.phat(nab["p"], [TS("2025-12-31")])
    rr, _, _ = DR.phat(nab["r"], [TS("2025-12-31")])
    assert rr[0] < pr[0]  # неутверждённые исходы известны — p̂ расширенного набора ниже прежнего


def test_piatyj_prohod_i_neutv_chitayutsya_16_sluchaev(k5):
    assert len(k5["N"]) == 16 and (k5["N"]["rek_publ_data"] <= TS("2026-02-03")).all()
    assert len(k5["F"]) >= 134 and len(k5["S"]) == 134


def test_kontrol_v_nabore_vse_rekomendacii_zhestkogo_nabora_nadmnozhestvo_rasshirennogo(nab):
    k = lambda e: set(zip(e["ticker"], e["R"], e["dps"].round(9)))
    assert k(nab["r"]) <= k(nab["zh"]) and k(nab["p"]) <= k(nab["r"])


def vtoroj_papka(tmp_path):
    p = tmp_path / "div_k19_dop"
    p.mkdir()
    pk = pd.read_csv(F5.PAPKA5 / "PAKET_N1.csv")
    pk.head(1).to_csv(p / "PAKET_D1.csv", index=False)  # то же событие вторым проходом: сведение его не удваивает
    nt = pd.read_csv(F5.PAPKA5 / "NEUTV_N1.csv")
    z = nt.iloc[[0]].copy()
    z["rek_dps"] = z["rek_dps"] * 2
    z.to_csv(p / "NEUTV_D1.csv", index=False)  # тот же ключ — заменяет случай первого прохода
    return p, nt.iloc[0]


def test_stupen_vtoroj_na_vremennom_kataloge_tot_zhe_format(tmp_path, monkeypatch):
    p, r = vtoroj_papka(tmp_path)
    monkeypatch.setattr(F5, "PAPKA_DOP", p)
    kx = K.kontekst19("vtoroj", False)
    assert kx["info"]["zameneno"] == 1 and kx["info"]["dobavleno"] == 0 and len(kx["k5"]["N"]) == 16
    n = kx["k5"]["N"].set_index(["ticker", "rek_publ_data"])
    assert n.loc[(r["ticker"], TS(r["rek_publ_data"])), "rek_dps"] == 2 * r["rek_dps"]
    assert len(kx["k5"]["S"]) == 134  # дубль события не удвоил событий
    nb = K.nabory(kx["k5"])
    assert len(nb["p"]) == 68 and len(nb["r"]) in (73, 74)


def test_stupen_vtoroj_bez_kataloga_main_otkaz_rc2(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(F5, "PAPKA_DOP", tmp_path / "net")
    assert K.main(["krug19_ab", "--stupen", "vtoroj"]) == 2
    assert "ОТКАЗ" in capsys.readouterr().out
    assert K.main(["krug19_ab"]) == 2 and K.main(["krug19_ab", "--stupen", "tretij"]) == 2


def test_zapis_vtoroj_ne_stiraet_pervuyu_ryady_v_svoi_papki(tmp_path):
    t = lambda x: {"REZ_AB": pd.DataFrame({"pravilo": ["G19r"], "m17": [x]}), "POPYTKI_k19ab" + ("2" if x == 2.0 else ""): pd.DataFrame({"nomer": [1], "m17": [x]})}  # реестр — свой у каждой ступени
    r = lambda x: {"G19r_full_h5": pd.DataFrame({"f": [x]})}
    for st, x in (("pervyj", 1.0), ("vtoroj", 2.0)):
        assert K.zapis_ili_sverka(t(x), r(x), st, False, tmp_path / "t", tmp_path / "d")
    z = pd.read_csv(tmp_path / "t" / "REZ_AB.csv")
    assert list(z["stupen"]) == ["pervyj", "vtoroj"] and list(z["m17"]) == [1.0, 2.0]
    assert (tmp_path / "d" / "pervyj" / "G19r_full_h5.parquet").exists() and (tmp_path / "d" / "vtoroj" / "G19r_full_h5.parquet").exists()
    assert K.zapis_ili_sverka(t(1.0), r(1.0), "pervyj", True, tmp_path / "t", tmp_path / "d") and K.zapis_ili_sverka(t(2.0), r(2.0), "vtoroj", True, tmp_path / "t", tmp_path / "d")
    assert not K.zapis_ili_sverka(t(1.5), r(1.0), "pervyj", True, tmp_path / "t", tmp_path / "d")  # расхождение ловится, вторая ступень не мешает
    assert K.zapis_ili_sverka(t(1.0), r(1.0), "pervyj", False, tmp_path / "t", tmp_path / "d")
    assert list(pd.read_csv(tmp_path / "t" / "REZ_AB.csv")["m17"]) == [1.0, 2.0]  # повторная запись той же ступени — замена своих строк


def test_zapisannye_tablicy_pokrytie_h22_ne_nizhe_95_procentov():
    p = pd.read_csv(OUT / "POKRYTIE_AB.csv")
    x = p[(p["stupen"] == "pervyj") & (p["god"] == 0) & (p["gruppa"] == "есть строка факта")].set_index(["schet", "h"])["dolya_g2"]
    assert x[("gorizont", 22)] >= 0.95 and x[("lyuboj_gorizont", 0)] >= 0.95 - 1e-3, x.to_dict()


def test_blok_otcheta_stroki_ne_shire_60_znakov():
    txt = (OUT / "OTCHET_AB.md").read_text(encoding="utf-8")
    ins = txt.split("<!-- CHISLA:pervyj -->")[1].split("<!-- /CHISLA:pervyj -->")[0]
    shirokie = [s for s in ins.split("\n") if len(s) > 60 and not s.startswith("#")]
    assert not shirokie, shirokie[:3]


def test_reestry_lista_soglasovany_i_svod_ne_menyaet_chuzhie_listy():
    pop, otk = pd.read_csv(OUT / "POPYTKI_k19ab.csv"), pd.read_csv(OUT / "OTKRYTIYA_k19ab.csv")
    assert set(pop["kartochka"]) == {"K22AB"} and len(otk) == len(pop[pop["period"].isin(["full", "T2019"])])
    assert (otk["krug"] == 19).all() and otk["nakop_chisla_full"].is_monotonic_increasing and otk["nakop_chisla_T2019"].is_monotonic_increasing
    assert ("k19ab", "krug_19", "K22AB") in SV.LISTY_ITOG19AB and ("k19ab2", "krug_19", "K22AB2") in SV.LISTY_ITOG19AB and SV.LISTY_ITOG19V == SV.LISTY_ITOG19AB[:-2]
    assert SV.OTCHET_LISTA["k19ab"] == SV.OTCHET_LISTA["k19ab2"] == "OTCHET_AB.md"
    assert not (set(pop["pravilo"]) & {"G7d", "G18d", "G18r"})  # числа прежних листов в лист не входят

