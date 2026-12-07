"""K40: пара из разных вариантов — мера по худшему показателю, пара из одного варианта = ворота, исполнение по карточке, корреляция, повтор побайтно, мутанты."""
import numpy as np
import pandas as pd
import pytest

from kontr_pr_k40 import PRAVILA, SLED, ZAKR, katalog_par, rez_sint, znach
from moex_volatility.kontr.pravila import mera, para_smesh as pm

SH = ("sharpe_izbytochnyj", "dohodnost_pct", "prosadka_pct", "pribylnyh_pct")
S1_PLOHOJ_SHARPE = {"sharpe_izbytochnyj": 1.0, "dohodnost_pct": 4.3, "prosadka_pct": 6.0, "pribylnyh_pct": 57.1}      # отставание Шарпа 50 %, остальное в цели
S2_PLOHAYA_PROSADKA = {"sharpe_izbytochnyj": 1.98, "dohodnost_pct": 4.4, "prosadka_pct": 14.4, "pribylnyh_pct": 58.8}    # отставание просадки 200 %


def test_mera_pary_po_hudshemu_pokazatelyu():
    row = pm.ocenka_pary(S1_PLOHOJ_SHARPE, 100, S2_PLOHAYA_PROSADKA, 100)
    assert row["otst_S1_sharpe_izbytochnyj"] == pytest.approx(50.0) and row["otst_S2_prosadka_pct"] == pytest.approx(200.0)
    assert row["mera"] == pytest.approx(200.0)                          # не среднее (125), не S1 (50), не лучшее: наибольшее из восьми
    assert row["planka"] == 1 and row["malo_sdelok"] == 0              # Шарп обеих > 0,5, но не > 1,0 у S1 = 1,0 (граница, не строго больше)


def test_mutant_mera_ne_po_hudshemu(monkeypatch):
    for podmena in (lambda o: sum(o.values()) / len(o), lambda o: min(o.values()), lambda o: max(v for (s, k), v in o.items() if s == "S1")):
        monkeypatch.setattr(mera, "mera", podmena)
        with pytest.raises(AssertionError):
            test_mera_pary_po_hudshemu_pokazatelyu()


def test_malo_sdelok_u_odnoj_strategii():
    assert pm.ocenka_pary(S1_PLOHOJ_SHARPE, 49, S2_PLOHAYA_PROSADKA, 500)["malo_sdelok"] == 1


# ---------- пара из одного варианта = ворота ----------
A_S1, A_S2 = znach(0.9, 1.5, 3.3, 71.8), znach(0.8, 1.6, 3.9, 70.0, 130)
B_S1, B_S2 = znach(0.4, 0.8, 4.5, 41.8, 66), znach(0.5, 0.9, 4.7, 41.8, 66)


def kat_ab(tmp_path):
    zn = lambda a, b: {(s, e): (a, b) for s in ("osnovnoj", "2022_2025") for e in (ZAKR, SLED)}
    return katalog_par(tmp_path, {"A": ("10m", zn(A_S1, A_S2)), "B": ("1d", zn(B_S1, B_S2))})


def proverit_odin_variant(kat):
    for vid, (a, b) in (("A", (A_S1, A_S2)), ("B", (B_S1, B_S2))):
        for srez in ("osnovnoj", "2022_2025"):
            for e in (ZAKR, SLED):
                got = pm.otkrytyj(kat, vid, vid, srez, (e, e))
                ozhid = mera.ocenka({k: a[k] for k in SH}, {k: b[k] for k in SH}, a["sdelok"], b["sdelok"])
                assert got["mera"] == pytest.approx(ozhid[1]) and got["planka"] == ozhid[2]
                assert got["S1_sharpe_izbytochnyj"] == a["sharpe_izbytochnyj"] and got["S2_sharpe_izbytochnyj"] == b["sharpe_izbytochnyj"]


def test_para_odnogo_varianta_ravna_vorotam(tmp_path):
    proverit_odin_variant(kat_ab(tmp_path))


def test_mutant_s1_s2_pereputany(monkeypatch, tmp_path):
    kat = kat_ab(tmp_path)
    orig = pm.ocenka_pary
    monkeypatch.setattr(pm, "ocenka_pary", lambda a, n1, b, n2: orig(b, n2, a, n1))
    with pytest.raises(AssertionError):
        proverit_odin_variant(kat)


def test_mutant_pary_ne_iz_svoego_varianta(monkeypatch, tmp_path):
    """Пара из одного варианта берёт S2 из другого файла — мера не равна воротам."""
    kat = kat_ab(tmp_path)
    monkeypatch.setattr(pm, "otkrytyj", lambda k, s1, s2, srez, isp, _o=pm.otkrytyj: _o(k, s1, "B" if s1 == "A" else "A", srez, isp))
    with pytest.raises(AssertionError):
        proverit_odin_variant(kat)


def test_smeshannaya_para_s1_iz_pervogo_s2_iz_vtorogo(tmp_path):
    kat = kat_ab(tmp_path)
    row = pm.otkrytyj(kat, "A", "B", "osnovnoj", (SLED, ZAKR))
    assert [row[f"S1_{k}"] for k in SH] == [A_S1[k] for k in SH] and [row[f"S2_{k}"] for k in SH] == [B_S2[k] for k in SH]
    assert row["sdelok_S1"] == 100 and row["sdelok_S2"] == 66
    assert row["mera"] == pytest.approx(mera.ocenka({k: A_S1[k] for k in SH}, {k: B_S2[k] for k in SH}, 100, 66)[1])


def test_nastoyashchie_faily_vorot_g4():
    """G4: по выпущенным `VOROTA_*.csv` (числа открытого периода — только из них): AC01/AC01 на следующем баре и I06/I06 на закрытии t."""
    a = pm.otkrytyj(PRAVILA, "AC01", "AC01", "osnovnoj", (SLED, SLED))
    assert round(a["mera"], 1) == 65.3 and a["planka"] == 1
    i = pm.otkrytyj(PRAVILA, "I06", "I06", "osnovnoj", (ZAKR, ZAKR))
    assert round(i["mera"], 1) == 81.3 and i["planka"] == 0
    assert pm.ispolneniya(PRAVILA, "AC01", "AC01")["po_karte"] == (SLED, SLED) and pm.ispolneniya(PRAVILA, "I06", "I06")["po_karte"] == (ZAKR, ZAKR)


def test_ispolnenie_po_kartochke_i_yavnoe(tmp_path):
    kat = kat_ab(tmp_path)
    assert pm.ispolneniya(kat, "A", "B") == {"po_karte": (SLED, ZAKR), "oba_sled": (SLED, SLED)}     # внутридневной — следующий бар, дневной — закрытие t
    assert pm.ispolneniya(kat, "A", "B", ZAKR, SLED)["po_karte"] == (ZAKR, SLED)
    with pytest.raises(ValueError):
        pm.ispolneniya(kat, "A", "B", "x", None)


# ---------- корреляция ----------
def test_korrelyaciya_izvestnye_otvety():
    d = pd.bdate_range("2022-01-03", periods=50)
    x = pd.Series(np.random.default_rng(3).normal(0, 1, 50), index=d)
    assert pm.korrelyaciya(x, 2 * x + 1) == pytest.approx(1.0) and pm.korrelyaciya(x, -x) == pytest.approx(-1.0)
    assert np.isnan(pm.korrelyaciya(x, pd.Series(0.0, index=d))) and np.isnan(pm.korrelyaciya(x.iloc[:1], x.iloc[:1]))
    y = pd.Series(np.random.default_rng(4).normal(0, 1, 50), index=d)
    assert pm.korrelyaciya(x, y) == pytest.approx(np.corrcoef(x, y)[0, 1])
    sdvig = pd.Series(y.values, index=d + pd.Timedelta(days=7))                    # неделя = 5 торговых дней; общие даты — только пересечение
    assert pm.korrelyaciya(x, sdvig) == pytest.approx(np.corrcoef(x.iloc[5:].values, y.iloc[:45].values)[0, 1])


def test_razrabotka_korrelyaciya_i_mera_iz_ryadov():
    rez = rez_sint()
    row = pm.razrabotka(rez, rez, (ZAKR, SLED))
    r1, r2 = rez[0].S1, rez[1].S2
    assert row["korrelyaciya"] == pytest.approx(np.corrcoef(r1.port["trading_ret"], r2.port["trading_ret"])[0, 1])      # K40c (Д1): торговый ряд
    assert row["S1_sharpe_izbytochnyj"] == r1.shest["sharpe_izbytochnyj"] and row["S2_sharpe_izbytochnyj"] == r2.shest["sharpe_izbytochnyj"]
    assert row["sdelok_S1"] == 60


# ---------- файлы ----------
def razr_zaglushka(isp):
    return pm.razrabotka(rez_sint(), rez_sint(5, 6), isp)


def bloki(md):
    """Строки внутри блоков кода."""
    vnutri, out = False, []
    for s in md.splitlines():
        if s.startswith("```"):
            vnutri = not vnutri
        elif vnutri:
            out.append(s)
    return out


def test_postroit_shirina_povtor_i_ne_poschitano(tmp_path):
    (tmp_path / "in").mkdir()
    kat, out = kat_ab(tmp_path / "in"), tmp_path / "out"
    pm.postroit(kat, out, "A", "B", razr_zaglushka)
    f1 = {p.name: p.read_bytes() for p in out.iterdir()}
    pm.postroit(kat, out, "A", "B", razr_zaglushka)
    assert f1 == {p.name: p.read_bytes() for p in out.iterdir()} and set(f1) == {"PARA_A_B.md", "PARA_A_B.csv"}
    b = bloki(f1["PARA_A_B.md"].decode())
    assert len(b) > 60 and all(len(s) <= 60 for s in b) and sum("не посчитано" in s for s in b) == 8        # 2 режима × 2 открытых периода × 2 строки (торговый и полный ряд)
    t = pd.read_csv(out / "PARA_A_B.csv")
    assert len(t) == 6 and t[(t.period == "osnovnoj") & (t.rezhim == "po_karte")]["isp_S1"].iloc[0] == SLED


def test_korrelyaciya_otkrytogo_iz_fajla(tmp_path):
    (tmp_path / "in").mkdir()
    kat, out = kat_ab(tmp_path / "in"), tmp_path / "out"
    assert np.isnan(pm.korr_otkrytogo(kat, "A", "B", "po_karte", "osnovnoj"))
    pd.DataFrame([{"s1": "A", "s2": "B", "rezhim": r, "srez": s, "isp_S1": SLED, "isp_S2": ZAKR, "korrelyaciya": 0.25, "korrelyaciya_polnyj": 0.5, "dnej": 9} for r in pm.REZHIMY
                  for s in ("osnovnoj", "2022_2025")]).to_csv(kat / "PARA_A_B_korr_2226.csv", index=False)
    assert pm.korr_otkrytogo(kat, "A", "B", "oba_sled", "2022_2025") == 0.25
    pm.postroit(kat, out, "A", "B", razr_zaglushka)
    b = bloki((out / "PARA_A_B.md").read_text(encoding="utf-8"))
    assert sum("не посчитано" in s for s in b) == 0 and sum("0.250" in s for s in b) == 4 and sum("0.500" in s for s in b) == 4
    assert pm.korr_otkrytogo(kat, "A", "B", "po_karte", "osnovnoj", "korrelyaciya_polnyj") == 0.5
