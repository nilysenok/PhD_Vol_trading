"""M8c: сквозной прогон по синтетическому кэшу — таблица сделок, столбцы справа, сводки по торговавшим и изменившим, отчёт листа
из таблиц (`--otchet`) и его сверка (`--check`)."""
import io
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_otbor as M  # noqa: E402
import m_ustojch as U  # noqa: E402
import m_ustojch_otchet as OT  # noqa: E402
import m_ustojch_sdvig as SD  # noqa: E402
import m_ustojch_stat as ST  # noqa: E402
from test_m_ustojch_tablicy import zadacha  # noqa: E402,F401  (фикстура модуля)


def _df(teksty, k):
    return pd.read_csv(io.StringIO(teksty[k]), dtype={"hash": str})


def test_m_ustojch_tablicy_m8c_vosem_tablic_i_sdelki(zadacha):
    teksty, _, _ = zadacha
    assert len(U.FAJLY) == 8 and U.FAJLY["sdelki"] == "m_ustojch_sdelki.csv"
    d, p = _df(teksty, "sdelki"), _df(teksty, "period2")
    assert len(d) == 2 and list(d.columns[:5]) == U.IDENT
    assert list(d.columns[5:13]) == ["vhodov", "bumag_torgovalo", "dohod_vsego_pct", "dolya_dohoda_krupnejshej_sdelki",
                                     "krupnejshaya_sdelka", "sharpe_bez_krupnejshej_sdelki", "sharpe_bez_dvuh_krupnejshih",
                                     "dolya_pribylnyh_sdelok"]
    pech = p[p["period"].str.startswith("печать")].set_index("rol")["vhodov_vsego"]
    for r in d.itertuples():
        assert r.vhodov == pech[r.rol] and r.sdelok >= r.vhodov  # разворот — отдельная сделка, входом из нуля не считается


def test_m_ustojch_tablicy_m8c_novye_stolbcy_sprava_prezhnie_na_meste(zadacha):
    teksty, _, _ = zadacha
    for k in ("bez_bumagi", "sdvig"):
        cols = list(_df(teksty, k).columns)
        starye = U.IDENT + ST.STARYE[k]
        assert cols[:len(starye)] == starye, k
    assert list(_df(teksty, "bez_bumagi").columns[len(U.IDENT) + len(ST.STARYE["bez_bumagi"]):]) == [
        "torgovala", "torg_sharpe_min", "torg_sharpe_max", "torg_vyshe_nulya", "bumag_torgovalo"]
    assert list(_df(teksty, "butstrap").columns)[-1] == "dolya_vyshe_nulya_5_zeren"


def test_m_ustojch_tablicy_m8c_torgovala_soglasovana_s_sdelkami(zadacha):
    teksty, _, _ = zadacha
    b, s = _df(teksty, "bez_bumagi"), _df(teksty, "sdelki").set_index("rol")
    for rol, g in b.groupby("rol"):
        por, sv = g[g["tip"] == "bumaga"], g[g["tip"] == "svodka"].iloc[0]
        assert set(por["torgovala"]) <= {"да", "нет"}
        assert sv["bumag_torgovalo"] == (por["torgovala"] == "да").sum() == s.loc[rol, "bumag_torgovalo"]


def test_m_ustojch_tablicy_m8c_sdvig_izmenil_soglasovan_s_bazoj(zadacha):
    teksty, _, _ = zadacha
    d = _df(teksty, "sdvig")
    for rol, g in d.groupby("rol"):
        baza = g[g["tip"] == "baza"].iloc[0]
        sd, sv = g[g["tip"] == "sdvig"], g[g["tip"] == "svodka"].iloc[0]
        assert pd.isna(baza["izmenil"]) and set(sd["izmenil"]) <= {"да", "нет"}
        for r in sd.itertuples():  # перепроверка по записанным (округлённым) числам: «нет» — все шесть совпали
            raven = all(abs(getattr(r, k) - baza[k]) <= 1e-6 for k in M.POKAZ)
            assert (r.izmenil == "нет") <= raven
        assert sv["chislo_izmenivshih"] == (sd["izmenil"] == "да").sum() and sv["chislo_neizmenivshih"] == (sd["izmenil"] == "нет").sum()
        assert sv["chislo_izmenivshih"] + sv["chislo_neizmenivshih"] == len(sd)
        izm = sd[sd["izmenil"] == "да"]["sharpe_ew"]
        if len(izm):
            assert sv["izm_sharpe_mediana"] == pytest.approx(izm.median(), abs=1e-6)
        assert SD.izmenil({k: baza[k] for k in M.POKAZ}, baza) == "нет"


def test_m_ustojch_tablicy_m8c_otchet_iz_tablic_i_sverka(zadacha, tmp_path):
    teksty, vs, _ = zadacha
    t = OT.sobrat(teksty)
    assert t == OT.sobrat(teksty)  # детерминирован: без дат и времени
    assert "S5 №1 (лучшая по мере)" in t and "S5 №2 (выбраны по 2018–2021)" in t and "Вклад отдельных сделок" in t
    put = tmp_path / "M7_OTCHET.md"
    assert U.sverit_otchet(teksty, put) == [put.name]  # файла нет
    U.zapisat_otchet(teksty, put)
    assert U.sverit_otchet(teksty, put) == []
    put.write_text(put.read_text(encoding="utf-8").replace("S5 №1", "S5 №9", 1), encoding="utf-8")
    assert U.sverit_otchet(teksty, put) == [put.name]  # устаревший отчёт (другая пара) не проходит


def test_m_ustojch_tablicy_m8c_otchet_menyaetsya_vmeste_s_tablicami(zadacha):
    teksty, _, _ = zadacha
    sd = _df(teksty, "sdelki")
    sd.loc[0, "vhodov"] += 1
    novye = {**teksty, "sdelki": sd.to_csv(index=False)}
    assert OT.sobrat(novye) != OT.sobrat(teksty)
