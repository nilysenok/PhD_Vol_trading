"""M7, G3: хвост 2026 строится по данным до 01.01.2026 — подмена цен 2026 года не меняет выбранные конфигурации хвоста;
выбор вариантов не читает таблицы 1 и 2; даты в выходах (после 03.02.2026 — отказ; в таблицах 3–7 — не позже 30.12.2025)."""
import re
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
import test_m_chestnost as C  # noqa: E402
import test_m_sintez as S  # noqa: E402

T_HVOST = pd.Timestamp("2026-01-01")
VARIANTY = ([{"okno": o, "pereotbor": p, "ansambl": 5} for o in ("rasshir", "poslednie_3_let") for p in ("god", "polgoda", "kvartal")]
            + [{"okno": "fiks_do_2021", "ansambl": 5}])
SKRIPTY = Path(__file__).resolve().parents[2] / "scripts" / "diap"


def test_m_ustojch_hvost_podmena_cen_2026_ne_menyaet_vybor():
    for v in VARIANTY:
        assert C.narushenie(v, T_HVOST) is None, v
    assert C.narushenie({"pereotbor": "kvartal", "ansambl": 5, "kriterij": "dohodnost"}, T_HVOST) is None


def test_m_ustojch_hvost_myutaciya_okno_s_cenoj_2026_lovitsya(monkeypatch):
    """Подложенная ошибка: окно отбора на 01.01.2026 включает бар, доходность которого считается по цене даты T (2026 год)."""
    chestnoe = M.okno_otbora

    def oshibochnoe(daty, T, v, nachalo_sled=None, warmup=200):
        a, b = chestnoe(daty, T, v, nachalo_sled, warmup)
        return a, b + 1

    assert all(C.narushenie(v, T_HVOST) is None for v in VARIANTY[:3])
    monkeypatch.setattr(M, "okno_otbora", oshibochnoe)
    assert any(C.narushenie(v, T_HVOST) is not None for v in VARIANTY[:3]), "подмена цен 2026 года не замечена"


def test_m_ustojch_hvost_karta_ne_pozzhe_01_01_2026():
    U.proverit_hvost_karty({"A": [("2022-01-01", [1]), ("2026-01-01", [2])]})
    with pytest.raises(V.OtkazVarianta):
        U.proverit_hvost_karty({"A": [("2022-01-01", [1]), ("2026-04-01", [2])]})
    with pytest.raises(V.OtkazVarianta):
        U.proverit_hvost_karty({"A": []})


def test_m_ustojch_hvost_vid_ne_pokazyvaet_bary_posle_30_12_2025():
    kesh = S.kesh_iz_cen({"A": S.ceny(3)})
    vid = V.Vid(kesh, "2025-12-30")
    assert vid.daty("A").max() == np.datetime64("2025-12-30") and len(vid.lr("A")) == vid.dlina("A")
    c = S.ceny(3)
    itog = {"A": (1042, S.pozicii_igr(c)[0][1042:])}
    tab = V.tablica(vid, itog, "S5")
    assert tab["date"].max() == pd.Timestamp("2025-12-30") and len(tab) == vid.dlina("A") - 1042


def test_m_ustojch_hvost_vybor_ne_chitaet_tablicy_1_i_2():
    """Функции выбора вариантов (m_krug*, m_vybor*, m_otbor, …) не обращаются ни к m_period2/m_hvost, ни к модулям M7."""
    fajly = sorted({*SKRIPTY.glob("m_krug*.py"), *SKRIPTY.glob("m_vybor*.py"), *SKRIPTY.glob("m_otbor*.py"),
                    *SKRIPTY.glob("m_obshchij*.py"), *SKRIPTY.glob("m_blok*.py"), *SKRIPTY.glob("m_validaciya*.py"),
                    *SKRIPTY.glob("m_rezhim*.py"), *SKRIPTY.glob("m_tablicy2*.py"), *SKRIPTY.glob("m_reestr*.py")})
    assert len(fajly) >= 8
    for f in fajly:
        tekst = f.read_text(encoding="utf-8")
        assert not re.search(r"m_period2|m_hvost|m_ustojch(?!ivost)", tekst), f"{f.name} обращается к таблицам 1–2 или модулям M7"


def test_m_ustojch_hvost_proverit_daty():
    ok = {"period2": "a,2026-02-03\n", "hvost": "a,2026-01-05\n", "gody": "a,2025-12-30\n", "sdvig": "a\n"}
    assert U.proverit_daty(ok)["period2"] == pd.Timestamp("2026-02-03") and U.proverit_daty(ok)["sdvig"] is None
    for k, t in (("period2", "2026-02-04"), ("hvost", "2027-01-01"), ("gody", "2026-01-05"), ("butstrap", "2026-02-03"),
                 ("ispolnenie", "2026-01-05")):
        with pytest.raises(V.OtkazVarianta):
            U.proverit_daty({k: f"x,{t}\n"})


def _tablicy_otbora(tmp):
    pd.DataFrame({"krug": ["1", "все", "1", "2", "все"], "nomer_S5": [5, 5, 5, 209, 209], "nomer_S6": [8, 8, 9, 204, 204],
                  "mera_S5": [0.98, 0.98, 0.98, 0.89, 0.89], "mera_S6": [1.0, 1.0, 1.07, 1.01, 1.01],
                  "mera": [1.0, 1.0, 1.07, 1.01, 1.01], "planka": ["нет"] * 5,
                  "pravilo": ["до Д-010", "до Д-010", "Д-010", "Д-010", "Д-010"]}).to_csv(tmp / "m_pary.csv", index=False)
    for k, nom in ((1, (5, 8, 9)), (2, (209, 204))):
        pd.DataFrame([{"krug": k, "nomer": n, "strategiya": s, "hash": f"h{n}{s}"} for n in nom for s in ("S5", "S6")]
                     ).to_csv(tmp / f"m_krug{k}_varianty.csv", index=False)
    pd.DataFrame([{"stroka": "выбран по 2018–2021", "strategiya": s, "krug": 2, "nomer": n, "hash": f"h{n}{s}"}
                  for s, n in (("S6", 201), ("S5", 215))] + [{"stroka": "пара выбранных", "strategiya": "S5×S6"}]
                 ).to_csv(tmp / "m_vybor_po_validacii.csv", index=False)


def test_m_ustojch_hvost_varianty_iz_tablic_i_smena_pary(tmp_path):
    _tablicy_otbora(tmp_path)
    vs = V.vse_varianty(tmp_path)
    assert [(v["rol"], v["strategiya"], v["krug"], v["nomer"], v["hash"]) for v in vs] == [
        ("luchshij_po_mere", "S5", 2, 209, "h209S5"), ("luchshij_po_mere", "S6", 2, 204, "h204S6"),
        ("vybran_po_2018_2021", "S5", 2, 215, "h215S5"), ("vybran_po_2018_2021", "S6", 2, 201, "h201S6")]
    # после следующего круга строка «все» меняется — перезапуск берёт новую пару
    pary = pd.read_csv(tmp_path / "m_pary.csv", dtype={"krug": str})
    novye = pd.DataFrame([{"krug": "3", "nomer_S5": 301, "nomer_S6": 204, "mera_S5": 0.5, "mera_S6": 1.01, "mera": 1.01,
                           "planka": "нет", "pravilo": "Д-010"},
                          {"krug": "все", "nomer_S5": 301, "nomer_S6": 204, "mera_S5": 0.5, "mera_S6": 1.01, "mera": 1.01,
                           "planka": "нет", "pravilo": "Д-010"}])
    pd.concat([pary, novye]).to_csv(tmp_path / "m_pary.csv", index=False)
    pd.DataFrame([{"krug": 3, "nomer": 301, "strategiya": "S5", "hash": "h301S5"}]).to_csv(tmp_path / "m_krug3_varianty.csv", index=False)
    novye_vs = V.varianty_luchshej_pary(tmp_path)
    assert [(v["strategiya"], v["krug"], v["nomer"], v["hash"]) for v in novye_vs] == [("S5", 3, 301, "h301S5"), ("S6", 2, 204, "h204S6")]


def test_m_ustojch_hvost_variant_bez_stroki_kruga_otkaz(tmp_path):
    _tablicy_otbora(tmp_path)
    pary = pd.read_csv(tmp_path / "m_pary.csv", dtype={"krug": str})
    pary.loc[pary["krug"] == "2", "nomer_S5"] = 999
    pary.to_csv(tmp_path / "m_pary.csv", index=False)
    with pytest.raises(V.OtkazVarianta):
        V.varianty_luchshej_pary(tmp_path)
