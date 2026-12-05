"""M7: сквозной прогон по синтетическому кэшу и частям прогона — семь таблиц, --check побайтно, сверка с реестром (G2)."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_otbor as M  # noqa: E402
import m_ustojch as U  # noqa: E402
import m_ustojch_varianty as V  # noqa: E402
import test_m_sintez as S  # noqa: E402

CELI = {"S5": [1.28, 1.8, 1.1, 0.74, -1.9, 57.8], "S6": [2.06, 3.7, 3.1, 2.0, -4.7, 61.4]}
TIKERY = ("AAA", "BBB", "CCC")


@pytest.fixture(scope="module")
def zadacha(tmp_path_factory):
    papka = tmp_path_factory.mktemp("kesh")
    c = {t: S.ceny(30 + i) for i, t in enumerate(TIKERY)}
    kesh = S.kesh_iz_cen(c)
    v = M.normirovat({"pereotbor": "kvartal", "ansambl": 5})
    karta = []
    itog = M.pozicii_strategii(kesh, "S5", v, karta=karta)
    pk = papka / "krug2" / "chast"
    pk.mkdir(parents=True)
    for t in TIKERY:
        np.savez(pk / f"hh_{t}.npz", i0=np.int64(itog[t][0]), pos=itog[t][1], klyuch=np.array(""),
                 karta=np.array(json.dumps([x for x in karta if x[1] == t])))
    vs = [{"rol": r, "strategiya": "S5", "krug": 2, "nomer": n, "hash": "hh"} for r, n in (("luchshij_po_mere", 1), ("vybran_po_2018_2021", 2))]
    rf = pd.Series(0.07, index=pd.date_range("2021-06-01", "2026-02-03"))
    teksty = U.postroit(papka, varianty=vs, kesh=kesh, rf=rf, celi=CELI, soobshchat=lambda *_: None)
    return teksty, vs, itog


def _df(teksty, k):
    return pd.read_csv(io.StringIO(teksty[k]), dtype={"hash": str})


def test_m_ustojch_tablicy_sem_tablic_dlya_dvuh_rolej(zadacha):
    teksty, vs, _ = zadacha
    assert list(teksty) == list(U.FAJLY)
    chisla = {"period2": 4, "hvost": 2, "gody": 8, "bez_bumagi": 2 * (3 + 1), "sdvig": 2 * (1 + 6 + 1), "butstrap": 4, "ispolnenie": 4}
    for k, n in chisla.items():
        d = _df(teksty, k)
        assert len(d) == n and list(d.columns[:5]) == U.IDENT, k
        assert set(d["rol"]) == {"luchshij_po_mere", "vybran_po_2018_2021"}


def test_m_ustojch_tablicy_period2_pechat_i_period_2(zadacha):
    teksty, _, itog = zadacha
    d = _df(teksty, "period2")
    p, p2 = d[d["period"].str.startswith("печать")].iloc[0], d[d["period"].str.startswith("период 2")].iloc[0]
    assert p["data_konca"] == "2025-12-30" and p2["data_konca"] == "2026-02-03" and p2["dnej"] > p["dnej"]
    assert p["data_nachala"] == p2["data_nachala"] == "2022-01-03"
    assert p["mera_strategii"] == pytest.approx(M.mera_strategii([p[k] for k in M.POKAZ], CELI["S5"])[1], abs=1e-6)


def test_m_ustojch_tablicy_ispolnenie_ishodnoe_ravno_pechati(zadacha):
    teksty, _, _ = zadacha
    d, e = _df(teksty, "period2"), _df(teksty, "ispolnenie")
    p = d[d["period"].str.startswith("печать")]
    ish = e[e["ispolnenie"] == U.ISHODNOE]
    for k in M.POKAZ:
        assert np.allclose(p[k].values, ish[k].values, atol=1e-9)
    d1 = e[e["ispolnenie"] == U.D_PLYUS_1]
    assert not np.allclose(d1["sharpe_ew"].values, ish["sharpe_ew"].values)  # сдвиг исполнения меняет результат
    assert np.allclose(d1["ekspoziciya_pct"].values, ish["ekspoziciya_pct"].values, atol=0.1)


def test_m_ustojch_tablicy_gody_vhody_v_summe_dayut_vsego(zadacha):
    teksty, _, _ = zadacha
    g, p = _df(teksty, "gody"), _df(teksty, "period2")
    pechat = p[p["period"].str.startswith("печать")].set_index("rol")["vhodov_vsego"]
    for rol, sub in g.groupby("rol"):
        assert sub["vhodov_v_godu"].sum() == pechat[rol] and list(sub["god"]) == [2022, 2023, 2024, 2025]


def test_m_ustojch_tablicy_bez_bumagi_deleni_na_chislo_ostavshihsya(zadacha):
    teksty, _, _ = zadacha
    d = _df(teksty, "bez_bumagi")
    por = d[d["tip"] == "bumaga"]
    assert set(por["bumag_v_portfele"]) == {2} and sorted(por["bez_bumagi"].unique()) == sorted(TIKERY)
    sv = d[d["tip"] == "svodka"].iloc[0]
    assert sv["iz"] == 3 and sv["sharpe_min"] == por[por["rol"] == sv["rol"]]["sharpe_ew"].min()


def test_m_ustojch_tablicy_sdvig_baza_i_svodka(zadacha):
    teksty, _, _ = zadacha
    d = _df(teksty, "sdvig")
    p = _df(teksty, "period2")
    baza = d[d["tip"] == "baza"].iloc[0]
    pech = p[p["period"].str.startswith("печать")].iloc[0]
    assert baza["sharpe_ew"] == pytest.approx(pech["sharpe_ew"], abs=1e-9) and baza["dolya_zamenennyh"] == 0.0
    assert len(d[d["tip"] == "sdvig"]) == 12 and d[d["tip"] == "svodka"]["chislo_sdvigov"].notna().all()


def test_m_ustojch_tablicy_check_pobajtno(zadacha, tmp_path):
    teksty, _, _ = zadacha
    U.zapisat(teksty, tmp_path)
    assert U.sverit_fajly(teksty, tmp_path) == []
    f = tmp_path / U.FAJLY["gody"]
    f.write_bytes(f.read_bytes().replace(b"2022", b"2023", 1))
    assert U.sverit_fajly(teksty, tmp_path) == [U.FAJLY["gody"]]
    f.unlink()
    assert U.FAJLY["gody"] in U.sverit_fajly(teksty, tmp_path)


def _reestr(teksty, tmp, smeshchenie):
    p = _df(teksty, "period2")
    p = p[p["period"].str.startswith("печать")].iloc[:1]
    rows = [{"hash": "hh", "strategiya": "S5", **{f"S5_{k}": float(p[k].iloc[0]) + smeshchenie for k in M.POKAZ}}]
    pd.DataFrame(rows).to_csv(tmp / "reestr.csv", index=False)
    return tmp / "reestr.csv"


def test_m_ustojch_tablicy_sverka_s_reestrom(zadacha, tmp_path):
    teksty, _, _ = zadacha
    assert U.sverit_s_reestrom(teksty, _reestr(teksty, tmp_path, 4e-7)) == pytest.approx(4e-7, abs=1e-9)
    with pytest.raises(V.OtkazVarianta):
        U.sverit_s_reestrom(teksty, _reestr(teksty, tmp_path, 1e-4))


def test_m_ustojch_tablicy_chast_ne_do_konca_ryada_otkaz(zadacha):
    _, _, itog = zadacha
    kesh = S.kesh_iz_cen({t: S.ceny(30 + i) for i, t in enumerate(TIKERY)})
    V.sverit_dlinu(kesh, itog)
    korotkij = {t: (i0, p[:-1]) for t, (i0, p) in itog.items()}
    with pytest.raises(V.OtkazVarianta):
        V.sverit_dlinu(kesh, korotkij)
