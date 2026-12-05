"""M8a: замечание 6 (круг 0 и таблицы M1 сверяются шагами m_proverka.py), замечание 7 (шаг «устойчивость M7»), замечание 8 (маркер
integr), раздел Б (Шарп S5 при весах, обратных волатильности). Синтетика; таблицы M1 — по настоящим файлам (без долгого счёта).
Мутации — test_m_mutacii_integr.py."""
import csv
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import l7_ocenka as O  # noqa: E402
import m_klyuchi as KL  # noqa: E402
import m_krug as K  # noqa: E402
import m_obratnye_vol as OV  # noqa: E402
import m_otbor as M  # noqa: E402
import m_proverka as PR  # noqa: E402
import m_proverka_dop as D2  # noqa: E402
import m_proverka_m1 as M1  # noqa: E402
import m_rezhim as R  # noqa: E402
import m_validaciya as VD  # noqa: E402
import test_m_krug2_oblochka as OBL  # noqa: E402
import test_m_krug2_rezhim as RZ  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TABL = ROOT / "docs/plany/diap/tables"


def shag(imya, f, k):
    return PR.vypolnit(imya, f, k, 300)


@pytest.fixture
def karta_podmena(monkeypatch):
    monkeypatch.setattr(K, "zagruzit_kartochku", lambda kartochka: OBL.KART)


# --- замечание 6: круг 0 ------------------------------------------------------------------------------------------------------
def test_m_krug4_a6_krug0_voproizvoditsya_pereschyotom_i_krasnyj_pri_isporchennoj_stroke(tmp_path, monkeypatch):
    k, rf, celi = OBL.kesh_dve(), M.stavka_klyuchevaya(), M.prochitat_celi()
    reestr = tmp_path / "reestr.csv"
    M.schitat(k, {"ansambl": 5}, rf, celi, 0, put_reestr=reestr)
    monkeypatch.setattr(D2, "Kesh", lambda papka: k)
    ctx = lambda **kw: SimpleNamespace(kesh=tmp_path, reestr=reestr, tabl=tmp_path / "t", processy=0, krug0=None, **kw)  # noqa: E731
    ok, detal = shag("круг 0", D2.sh_krug0, ctx(strok_kruga0=1))
    assert ok is True and "1 строк круга 0 пересчитаны" in detal, detal
    ok, detal = shag("круг 0", D2.sh_krug0, ctx())  # в реестре одна строка круга 0, цепочка ждёт пять
    assert ok is False and "ожидалось 5" in detal, detal
    stroki = K.chitat_reestr(reestr)
    stroki[0]["S5_sharpe_ew"] = f"{float(stroki[0]['S5_sharpe_ew']) + 0.001:.6f}"
    with open(reestr, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(stroki[0]))
        w.writeheader()
        w.writerows(stroki)
    ok, detal = shag("круг 0", D2.sh_krug0, ctx(strok_kruga0=1))
    assert ok is False and "круг 0 не воспроизводится" in detal, detal


def test_m_krug4_a6_sravnenie_tablicy_dopusk_i_stolbcy(tmp_path):
    f = pd.DataFrame({"stroka": ["a", "b"], "x": [1.0, 2.0], "y": [np.nan, 3.0]})
    f.to_csv(tmp_path / "t.csv", index=False)
    assert M1.sravnit("t.csv", tmp_path, f.assign(x=[1.0 + 1e-6, 2.0])) == 2  # разность округления — не красное
    for plohaya in (f.assign(x=[1.0, 2.001]), f.assign(stroka=["a", "c"]), f.assign(y=[1.0, 3.0]), f.rename(columns={"y": "z"}), f.iloc[:1]):
        with pytest.raises(M1.Net):
            M1.sravnit("t.csv", tmp_path, plohaya)


def rekonstrukciya_sohr():
    """Сохранённый пересчёт круга 0 по настоящим таблицам M1: E1, E2 — из m_etalony.csv, потолки а, б, в — из m_potolki.csv."""
    et, pot = pd.read_csv(TABL / "m_etalony.csv"), pd.read_csv(TABL / "m_potolki.csv")
    z = lambda t, imya: {s: list(t[(t["stroka"] == imya) & (t["strategiya"] == s)].iloc[0][M.POKAZ]) for s in ("S5", "S6")}  # noqa: E731
    sohr = {"e1": {"opisanie": {}, "z": z(et, M1.IMYA["E1"]), "tablicy": None},
            "e2": {"opisanie": {"nechestnoe_okno": True}, "z": z(et, M1.IMYA["E2"]), "tablicy": None}}
    for kod, (imya, _) in zip("abv", M1.T.GRANICY_STROKI[1:4]):
        sohr[kod] = {"opisanie": {"potolok": kod}, "z": z(pot, imya), "tablicy": None}
    return sohr


def test_m_krug4_a6_etalony_i_potolki_iz_pereschyota_ravny_tablicam_M1_i_krasnye_pri_podmene():
    rf, celi = M.stavka_klyuchevaya(), M.prochitat_celi()
    sohr = rekonstrukciya_sohr()
    et, pot, _, _ = M1.etalony_i_potolki(sohr, None, rf, celi)
    assert M1.sravnit("m_etalony.csv", TABL, et) == 8 and M1.sravnit("m_potolki.csv", TABL, pot) == 6  # V1/V0 L7 — из позиций L7
    sohr["e2"]["z"]["S6"][0] += 0.001  # E2 пересчитан иначе
    with pytest.raises(M1.Net, match="m_etalony.csv"):
        M1.sravnit("m_etalony.csv", TABL, M1.etalony_i_potolki(sohr, None, rf, celi)[0])
    sohr = rekonstrukciya_sohr()
    sohr["b"]["z"], sohr["v"]["z"] = sohr["v"]["z"], sohr["b"]["z"]  # показатели потолков (б) и (в) перепутаны
    with pytest.raises(M1.Net, match="m_potolki.csv"):
        M1.sravnit("m_potolki.csv", TABL, M1.etalony_i_potolki(sohr, None, rf, celi)[1])


def test_m_krug4_a6_nizhnyaya_granica_iz_sohranyonnyh_npy_ravna_tablice():
    kesh = SimpleNamespace(strategii=["S5", "S6"])
    assert M1.sravnit("m_nizhnyaya_granica.csv", TABL, M1.nizhnyaya_iz_npy(kesh, M.KESH_PO_UMOLCHANIYU)) == 12
    with pytest.raises(M1.Net):  # порядок стратегий другой — таблица не та
        M1.sravnit("m_nizhnyaya_granica.csv", TABL, M1.nizhnyaya_iz_npy(SimpleNamespace(strategii=["S6", "S5"]), M.KESH_PO_UMOLCHANIYU))


def test_m_krug4_a6_cherez_zapis_perehvatyvaet_tablicy_i_vozvrashchaet_zapis_dazhe_pri_oshibke(tmp_path):
    import m_diagnostika as D
    ish = D.zapis

    def pishet(imya):
        D.zapis(pd.DataFrame({"a": [1]}), imya)
        return "r"
    r, zahvat = M1.cherez_zapis(pishet, "m_x.csv")
    assert r == "r" and list(zahvat) == ["m_x.csv"] and D.zapis is ish and not (TABL / "m_x.csv").exists()
    with pytest.raises(ZeroDivisionError):
        M1.cherez_zapis(lambda: 1 / 0)
    assert D.zapis is ish


# --- замечание 7: устойчивость M7 ---------------------------------------------------------------------------------------------
def tablicy_ustojchivosti(tabl, para_luchshaya, para_vybor):
    """m_krug1_varianty, m_pary, m_vybor и семь таблиц устойчивости с вариантами (rol, S, krug, nomer, hash)."""
    tabl.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"krug": 1, "nomer": n, "strategiya": s, "hash": h, "mera_strategii": m, "vhodov_vsego": 5, "pustoj": "нет"}
                  for n, s, h, m in ((1, "S5", "a", 0.9), (2, "S5", "b", 0.8), (1, "S6", "c", 0.7), (2, "S6", "d", 1.0))]
                 ).to_csv(tabl / "m_krug1_varianty.csv", index=False)
    pd.DataFrame([{"krug": "все", "nomer_S5": 2, "nomer_S6": 1, "mera": 0.8, "pravilo": "Д-010"}]).to_csv(tabl / "m_pary.csv", index=False)
    pd.DataFrame([{"stroka": "выбран по 2018–2021", "strategiya": s, "krug": 1, "nomer": n, "hash": h}
                  for s, n, h in (("S5", 1, "a"), ("S6", 2, "d"))]).to_csv(tabl / "m_vybor_po_validacii.csv", index=False)
    stroki = [{"rol": rol, "strategiya": s, "krug": 1, "nomer": n, "hash": h}
              for rol, para in (("luchshij_po_mere", para_luchshaya), ("vybran_po_2018_2021", para_vybor)) for s, n, h in para]
    for imya in ("m_ustojch_gody", "m_ustojch_ispolnenie", "m_ustojch_butstrap", "m_ustojch_bez_bumagi", "m_ustojch_sdvig", "m_period2", "m_hvost"):
        pd.DataFrame(stroki).to_csv(tabl / f"{imya}.csv", index=False)


LUCHSHAYA, VYBOR = [("S5", 2, "b"), ("S6", 1, "c")], [("S5", 1, "a"), ("S6", 2, "d")]


def test_m_krug4_a7_ustojchivost_varianty_sovpadayut_s_paroj_i_check_ok(tmp_path, monkeypatch):
    tablicy_ustojchivosti(tmp_path / "t", LUCHSHAYA, VYBOR)
    vyzovy = []
    monkeypatch.setattr(D2.subprocess, "run", lambda cmd, **kw: vyzovy.append(cmd) or subprocess.CompletedProcess(cmd, 0, "OK\n1 с\n", ""))
    ok, detal = shag("устойчивость", D2.sh_ustojchivost, SimpleNamespace(tabl=tmp_path / "t", kesh=tmp_path))
    assert ok is True and len(vyzovy) == 1 and "--check" in vyzovy[0] and vyzovy[0][1].endswith("m_ustojch.py"), detal


@pytest.mark.parametrize("prichina", ["staraya_luchshaya", "staryj_vybor", "check_krasnyj"])
def test_m_krug4_a7_ustojchivost_ne_toj_pary_ili_check_krasnyj_ne_ok(tmp_path, monkeypatch, prichina):
    staraya = [("S5", 2, "b"), ("S6", 2, "d")]  # после нового круга лучший S6 стал № 1, таблицы M7 не перезапущены
    tablicy_ustojchivosti(tmp_path / "t", staraya if prichina == "staraya_luchshaya" else LUCHSHAYA,
                          [("S5", 1, "a"), ("S6", 1, "c")] if prichina == "staryj_vybor" else VYBOR)
    kod = 1 if prichina == "check_krasnyj" else 0
    monkeypatch.setattr(D2.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, kod, "РАСХОЖДЕНИЕ\n", ""))
    ok, detal = shag("устойчивость", D2.sh_ustojchivost, SimpleNamespace(tabl=tmp_path / "t", kesh=tmp_path))
    assert ok is False and ("check" in detal or "не ту пару" in detal), detal


def test_m_krug4_a7_ustojchivost_chast_tablic_s_drugoj_paroj_ne_ok(tmp_path, monkeypatch):
    tablicy_ustojchivosti(tmp_path / "t", LUCHSHAYA, VYBOR)
    pd.DataFrame([{"rol": "luchshij_po_mere", "strategiya": "S5", "krug": 1, "nomer": 1, "hash": "a"}]).to_csv(tmp_path / "t" / "m_hvost.csv", index=False)
    monkeypatch.setattr(D2.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "OK\n", ""))
    ok, detal = shag("устойчивость", D2.sh_ustojchivost, SimpleNamespace(tabl=tmp_path / "t", kesh=tmp_path))
    assert ok is False and "m_hvost.csv" in detal, detal


def test_m_krug4_a7_m_pary_ne_ravna_luchshemu_po_tablicam_ne_ok(tmp_path, monkeypatch):
    tablicy_ustojchivosti(tmp_path / "t", LUCHSHAYA, VYBOR)
    pd.DataFrame([{"krug": "все", "nomer_S5": 1, "nomer_S6": 1, "mera": 0.9, "pravilo": "Д-010"}]).to_csv(tmp_path / "t" / "m_pary.csv", index=False)
    monkeypatch.setattr(D2.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "OK\n", ""))
    ok, detal = shag("устойчивость", D2.sh_ustojchivost, SimpleNamespace(tabl=tmp_path / "t", kesh=tmp_path))
    assert ok is False and "m_pary.csv" in detal, detal


# --- круг без вариантов одной стратегии (круг 4 — только S6): пара по лучшим за все круги (Д-013) -----------------------------------
def tabl_variantov(krug, stroki):
    return pd.DataFrame([{"krug": krug, "nomer": n, "strategiya": s, "mera_strategii": m, "sharpe_ew": sh, "pustoj": p, "hash": f"h{krug}{n}"}
                         for n, s, m, sh, p in stroki])


def test_m_krug4_pary_krug_tolko_s6_beryot_s5_iz_proshlyh_krugov_i_ne_beryot_budushchie(tmp_path):
    from m_krug_tablicy import stroka_pary, tablica_pary
    k1 = tabl_variantov(1, [(1, "S5", 0.9, 0.1, "нет"), (2, "S6", 1.0, 0.1, "нет"), (3, "S5", 0.2, 5.0, "да")])  # лучший по мере S5 — пустой
    k4 = tabl_variantov(4, [(401, "S6", 0.95, 0.2, "нет"), (402, "S6", 0.5, 0.2, "да")])
    k5 = tabl_variantov(5, [(501, "S5", 0.1, 0.3, "нет")])  # круг из будущего не входит в пару круга 4
    vse = pd.concat([k1, k4, k5], ignore_index=True)
    r = stroka_pary("4", k4, vse)
    assert (r["nomer_S5"], r["nomer_S6"], r["mera"], r["planka"]) == (1, 401, 0.95, "П0")
    with pytest.raises(KeyError):  # без таблицы прошлых кругов S5 взять неоткуда — не угадываем
        stroka_pary("4", k4)
    put = tmp_path / "m_pary.csv"
    itog = tablica_pary(4, k4, put, vse=vse)
    assert list(itog[itog["krug"] == "4"][["nomer_S5", "nomer_S6"]].iloc[0]) == [1, 401]
    assert list(itog[itog["krug"] == "все"][["nomer_S5", "nomer_S6"]].iloc[0]) == [501, 401]  # лучшая за все круги — с кругом 5


# --- замечание 8: маркер integr -----------------------------------------------------------------------------------------------
def test_m_krug4_a8_marker_integr_otbiraet_mutacii_a_bystryj_progon_ih_ne_vklyuchaet():
    def sobrat(*argumenty):
        r = subprocess.run([sys.executable, "-m", "pytest", "tests/diap", "--collect-only", "-q", "-p", "no:cacheprovider", *argumenty],
                           cwd=ROOT, capture_output=True, text=True, timeout=300)
        return [s for s in r.stdout.splitlines() if "::" in s]
    integr = sobrat("-m", "integr")
    bystrye = sobrat("-k", "test_m_ and not integr")
    assert len(integr) >= 25 and all("test_m_mutacii_integr.py" in s for s in integr[:25])
    assert bystrye and not any("test_m_mutacii_integr.py" in s for s in bystrye)


# --- раздел Б: Шарп S5 при весах, обратных волатильности ----------------------------------------------------------------------
def test_m_krug4_b_sharpe_obratnye_vol_s5_po_skheme_pechati_s6_pusto(tmp_path, karta_podmena):
    k = OBL.kesh_dve()
    OBL.progon(tmp_path, 1, kesh=k)
    t = pd.read_csv(tmp_path / "tabl" / "m_krug1_varianty.csv")
    assert list(t.columns)[-5:-2] == ["poziciya_na_poslednem_bare", "sharpe_obratnye_vol", "sharpe_obratnye_vol_2018_2021"]  # + два столбца M9a
    assert t[t["strategiya"] == "S6"]["sharpe_obratnye_vol"].isna().all()
    s5, rf = t[t["strategiya"] == "S5"], M.stavka_klyuchevaya()
    assert s5["sharpe_obratnye_vol"].notna().all() and len(s5) == 4
    for r in s5.itertuples():
        itog, _ = K.prochitat_chasti(tmp_path / "kesh" / "krug1", r.hash, k.tikery)
        tabl = M.tablica_pozicij(k, itog, "S5_PivotPoints", "variant")
        nezavisimo = O.ocenit(tabl, rf, "S5", O.P1_END)[2]  # sharpe_pechat — функция схемы печати (S5: W2_InvVol)
        assert r.sharpe_obratnye_vol == pytest.approx(round(nezavisimo["sharpe_pechat"], 6), abs=1e-9)
        assert r.sharpe_ew == pytest.approx(round(nezavisimo["sharpe_ew"], 6), abs=1e-9)
    assert (abs(s5["sharpe_obratnye_vol"] - s5["sharpe_ew"]) > 1e-4).any(), "предпосылка: веса, обратные волатильности, дают другой Шарп"


def test_m_krug4_b_validaciya_sharpe_obratnye_vol_stolbec_s5_s6_pusto(tmp_path, karta_podmena):
    kv, put = RZ.kesh_iz(False), tmp_path / "m_validaciya.csv"
    VD.zapustit_validaciyu("KX", 1, 0, tmp_path / "kesh", strategii=("S5",), kesh=kv, put=put)
    stroki = VD.chitat_tablicu(put)
    assert VD.KOLONKI[-1] == "sharpe_obratnye_vol" and len(stroki) == 4 and all(r["sharpe_obratnye_vol"] != "" for r in stroki)
    r0 = stroki[0]
    itog, _ = K.prochitat_chasti(tmp_path / "kesh" / "validaciya" / "krug1", r0["hash"], kv.tikery)
    tabl = M.tablica_pozicij(kv, itog, "S5_PivotPoints", "variant")
    rf = M.stavka_klyuchevaya()
    assert float(r0["sharpe_obratnye_vol"]) == pytest.approx(round(OV.validaciya(tabl, rf, "S5"), 6), abs=1e-9)
    assert OV.validaciya(tabl, rf, "S6") is None and OV.test(kv, itog, rf, "S6") is None
    assert abs(float(r0["sharpe_obratnye_vol"]) - float(r0["sharpe_ew"])) > 1e-4  # не равные веса
    assert R.pokazateli_validacii(tabl, rf)["sharpe_ew"] == pytest.approx(float(r0["sharpe_ew"]), abs=1e-6)


def test_m_krug4_b_kontrol_chestnyj_sejchas_0_205_ravno_l7_svod():
    """Контроль: вариант V1 L7 («честный сейчас») S5 при весах, обратных волатильности: 0,205 (tables/l7_svod.csv)."""
    poz = pd.read_parquet(ROOT / "docs/plany/diap/vyhod/l7/pozicii_A_varianty.parquet")
    fr = poz[(poz["variant"] == "V1") & (poz["strategy"].str.startswith("S5"))]
    znach = O.ocenit(fr, M.stavka_klyuchevaya(), "S5", O.P1_END)[2]["sharpe_pechat"]
    svod = pd.read_csv(TABL / "l7_svod.csv")
    ozhidalos = float(svod[(svod["variant"] == "V1") & (svod["strategiya"] == "S5") & (svod["period"] == "P1")]["sharpe_pechat"].iloc[0])
    assert round(znach, 3) == 0.205 and znach == pytest.approx(ozhidalos, abs=1e-6)
    assert KL.hash_pokazatelej(["0.5", "1"]) == KL.hash_pokazatelej([0.5, 1.0])  # одно представление числа в хэше
