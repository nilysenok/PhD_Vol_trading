"""M9a, раздел Б и В: (Б1) доля веса на бумаги без сделок `obr_vol_ves_bez_sdelok_pct` — известный ответ; (Б2) строки с ролью
(лучший по мере / выбранный по 2018–2021) в таблицах лучшей пары; (Б3) `povtor_rezultata` — номер более раннего варианта той же
стратегии с теми же позициями (контроли круга 4: 402→202, 405→204, 408→407 — на настоящих таблицах в
test_m_krug5_real.py); (В) состав круга 5 = карточка K5.md, честность окна № 501 (3 года, переотбор раз в полгода). Синтетика."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_krug as K  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_obratnye_vol as OV  # noqa: E402
import m_otbor as M  # noqa: E402
import m_tablicy2 as T2  # noqa: E402
import test_m_chestnost as CH  # noqa: E402
import test_m_krug2_oblochka as OBL  # noqa: E402
import test_m_ustojch_stat as TS  # noqa: E402
from m_chtenie import data_v_indeks  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KARTOCHKI = ROOT / "docs/plany/diap/kartochki"


@pytest.fixture(autouse=True)
def karta_podmena(monkeypatch):
    monkeypatch.setattr(K, "zagruzit_kartochku", lambda kartochka: OBL.KART)


# --- Б1: доля веса на бумаги без сделок до года -------------------------------------------------------------------------------------
def tablica_ves(monkeypatch):
    """A торгует с 2022 года, B — с 2024, C — никогда; веса по годам заданы (обратные волатильности подменены известными)."""
    dni = pd.bdate_range("2022-01-03", "2025-12-30")
    pos = {"A": np.where(dni.year == 2022, 1.0, 0.0), "B": np.where(dni.year >= 2024, -1.0, 0.0), "C": np.zeros(len(dni))}
    tab = pd.concat([pd.DataFrame({"ticker": t, "date": dni, "position": p, "daily_gross_return": 0.0, "test_year": dni.year})
                     for t, p in pos.items()], ignore_index=True)
    vesa = {2022: {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}, 2023: {"A": 0.5, "B": 0.3, "C": 0.2}, 2024: {"A": 0.6, "B": 0.1, "C": 0.3},
            2025: {"A": 0.2, "B": 0.5, "C": 0.3}}
    monkeypatch.setattr(OV, "vesa_po_godam", lambda d, shema, goda: vesa)
    return tab


def test_m_krug5_b1_ves_bez_sdelok_izvestnyj_otvet(monkeypatch):
    tab = tablica_ves(monkeypatch)
    po_godam = OV.ves_bez_sdelok_po_godam(tab, "S5")
    # 2023: до года торговал только A → B + C = 0,5; 2024: A (2022) → B + C = 0,4; 2025: A и B (2024) → C = 0,3; первый год (2022) не считается
    assert sorted(po_godam) == [2023, 2024, 2025]
    assert po_godam[2023][0] == pytest.approx(0.5) and po_godam[2024][0] == pytest.approx(0.4) and po_godam[2025][0] == pytest.approx(0.3)
    assert po_godam[2024][1] == pytest.approx({"B": 0.1, "C": 0.3}) and po_godam[2025][1] == pytest.approx({"C": 0.3})
    assert OV.ves_bez_sdelok(tab, "S5") == pytest.approx(50.0)  # наибольшая по годам, в процентах
    assert OV.ves_bez_sdelok(tab, "S6") is None and OV.ves_bez_sdelok_po_godam(tab, "S6") == {}


def test_m_krug5_b1_bumaga_s_pervoj_sdelkoj_v_etom_godu_eshchyo_bez_sdelok(monkeypatch):
    """B входит в позицию в 2024 году: для веса 2024 года B — «без сделок до года» (торговать начал в этом году), с 2025 — нет."""
    tab = tablica_ves(monkeypatch)
    po_godam = OV.ves_bez_sdelok_po_godam(tab, "S5")
    assert "B" in po_godam[2024][1] and "B" not in po_godam[2025][1]


def test_m_krug5_b1_odin_god_v_periode_none(monkeypatch):
    tab = tablica_ves(monkeypatch)
    odin = tab[tab["date"].dt.year == 2022]
    monkeypatch.setattr(OV, "vesa_po_godam", lambda d, shema, goda: {2022: {"A": 1.0}})
    assert OV.ves_bez_sdelok(odin, "S5") is None


# --- Б2: строки с ролью -----------------------------------------------------------------------------------------------------------
def tablica_rolej():
    chast = lambda h, n, s, m, p="нет": {"hash": h, "krug": 1, "nomer": n, "strategiya": s, "mera_strategii": m, "pustoj": p,  # noqa: E731
                                          "sharpe_ew": 0.1}
    vse = pd.DataFrame([chast("a1", 1, "S5", 0.9), chast("a2", 2, "S5", 0.3), chast("a3", 3, "S5", 0.1, "да"), chast("a4", 4, "S5", 0.6),
                        chast("b1", 1, "S6", 0.8), chast("b2", 2, "S6", 0.4)])
    zn = lambda h, sh, v: {"hash": h, **{k: 0.0 for k in T2.VALID_KOLONKI}, "sharpe_ew_2018_2021": sh, "vhodov_vsego_2018_2021": v}  # noqa: E731
    val = pd.DataFrame([zn("a1", 0.1, 30), zn("a2", 0.2, 30), zn("a4", 0.9, 30), zn("a3", 2.0, 5), zn("b1", 0.5, 30), zn("b2", 0.7, 30)])
    return vse, val


def test_m_krug5_b2_roli_luchshij_i_vybrannyj_odin_variant_dve_roli():
    vse, val = tablica_rolej()
    roli = [(s, r["hash"], rol) for s, r, rol in T2.varianty_s_rolyami(vse, val)]
    # S5: лучший непустой по мере — a2 (a3 пустой), выбран по 2018–2021 — a4 (a3 — меньше 17 входов); S6: лучший b2 = выбранный b2
    assert roli == [("S5", "a2", T2.ROL_LUCHSHIJ), ("S6", "b2", f"{T2.ROL_LUCHSHIJ}; {T2.ROL_VYBRAN}"), ("S5", "a4", T2.ROL_VYBRAN)]
    assert [(s, r["hash"], rol) for s, r, rol in T2.varianty_s_rolyami(vse, None)] == [("S5", "a2", T2.ROL_LUCHSHIJ), ("S6", "b2", T2.ROL_LUCHSHIJ)]
    assert T2.varianty_s_rolyami(vse, val.iloc[0:0])[0][2] == T2.ROL_LUCHSHIJ  # пустая валидация — выбранных нет


# --- Б3: повтор результата ----------------------------------------------------------------------------------------------------------
def test_m_krug5_b3_povtor_rezultata_nomer_bolee_rannego_togo_zhe_varianta(tmp_path):
    k = OBL.kesh_dve()
    OBL.progon(tmp_path, 1, kesh=k)
    pk, reestr = tmp_path / "kesh" / "krug1", tmp_path / "reestr.csv"
    kart = OBL.KART
    spisok = K.spisok_variantov(kart)
    bez = T2.tablica_variantov(kart, 1, spisok, reestr, pk, tmp_path / "tabl", kesh=k)
    assert bez["povtor_rezultata"].isna().all() or set(bez["povtor_rezultata"].dropna()) <= set(map(int, bez["nomer"]))
    nomer_s5 = list(bez[bez["strategiya"] == "S5"]["nomer"])
    h = {(n, s): hh for n, s, _, hh in spisok}
    # вариант 03 S5 получает позиции варианта 01 S5 (побайтно) — повтор № 1; S6 № 1 тех же позиций не повторяет (другая стратегия)
    for t in k.tikery:
        c = K.chitat_chast(pk, h[("01", "S5")], t)
        K.zapisat_chast(pk, h[("03", "S5")], t, c["i0"], c["pos"], c["karta"], K.klyuch_chasti(pk, h[("01", "S5")], t))
    posle = T2.tablica_variantov(kart, 1, spisok, reestr, pk, tmp_path / "tabl", kesh=k)
    pov = {(int(r.nomer), r.strategiya): r.povtor_rezultata for r in posle.itertuples()}
    assert pov[(3, "S5")] == 1 and pd.isna(pov[(1, "S5")]) and pd.isna(pov[(1, "S6")]), pov  # S6 № 1 = те же позиции, но другая стратегия
    assert nomer_s5 == sorted(nomer_s5)
    assert str(posle["povtor_rezultata"].dtype) == "Int64"


def test_m_krug5_b3_poz_hash_perioda_zavisit_ot_pozicij_a_ne_ot_hvosta_posle_perioda(tmp_path):
    k = OBL.kesh_dve()
    itog = {t: (0, np.zeros(len(k.daty(t)), dtype=np.int8)) for t in k.tikery}
    h0 = T.poz_hash_perioda(k, itog)
    izm = {t: (i0, p.copy()) for t, (i0, p) in itog.items()}
    izm["AAA"][1][len(izm["AAA"][1]) // 2] = 1  # позиция в середине периода
    assert T.poz_hash_perioda(k, izm) != h0
    hvost = {t: (i0, p.copy()) for t, (i0, p) in itog.items()}
    hvost["AAA"][1][-1] = 1  # последний бар истории (после 30.12.2025) в период оценки не входит
    assert T.poz_hash_perioda(k, hvost) == h0


# --- В: состав круга 5 равен карточке K5.md; честность окна № 501 -----------------------------------------------------------------
def opisaniya_md():
    """{номер: (стратегия, шарп/экспозиция/входов)} из таблицы сетки карточки K5.md."""
    tekst = (KARTOCHKI / "K5.md").read_text(encoding="utf-8")
    return {m.group(1): (m.group(2), m.group(3).strip()) for m in re.finditer(r"^\| (5\d\d) \| (S[56]) \|.*\| ([^|]+) \|$", tekst, re.M)}


def test_m_krug5_v_kompoziciya_varianty_json_ravny_kartochke_md_i_ne_povtoryayut_proshlye_hashi():
    kart = json.loads((KARTOCHKI / "K5_varianty.json").read_text(encoding="utf-8"))["varianty"]
    md = opisaniya_md()
    assert sorted(md) == sorted(kart) == ["501", "502", "503", "504", "505", "506", "507"]
    for n, v in kart.items():
        assert v["strategii"] == [md[n][0]] and v["gruppa"] == md[n][1], n  # стратегия и «Шарп / экспозиция / входов» — как в карточке
        assert v["pole"]["kriterij"] == "dohodnost_k_prosadke" and v["pole"]["ansambl_po_raznym_ryadam"] is True  # «куст» у всех семи
    assert [n for n, v in kart.items() if v["strategii"] == ["S6"]] == ["501", "502", "503", "504"]  # S6 — 4 попытки, S5 — 3
    assert [n for n, v in kart.items() if v["strategii"] == ["S5"]] == ["505", "506", "507"]
    pole = {n: v["pole"] for n, v in kart.items()}
    assert pole["501"] == {"kriterij": "dohodnost_k_prosadke", "ansambl_po_raznym_ryadam": True, "okno": "poslednie_3_let", "pereotbor": "polgoda"}
    assert pole["505"]["komissiya_otbora"] == 0.001 and pole["505"]["okno"] == "poslednie_3_let" and pole["503"]["pereotbor"] == "kvartal"
    assert pole["503"]["sostav"] == "tolko_pribylnye_na_okne" and pole["503"]["ansambl"] == 20 and pole["507"]["ansambl"] == 5
    assert {n for n in ("502", "504", "506", "507")} == {n for n, p in pole.items() if p.get("ob_ekt") == "obshchie"}
    hashi = [M.hash_opisaniya(M.normirovat({**v["pole"], "strategiya": s})) for v in kart.values() for s in v["strategii"]]
    assert len(set(hashi)) == 7  # семь различных описаний
    with open(ROOT / "docs/plany/diap/reestr_popytok.csv", encoding="utf-8", newline="") as f:
        import csv
        proshlye = {r["hash"] for r in csv.DictReader(f) if r["krug"] in ("0", "1", "2", "3", "4")}
    assert not proshlye & set(hashi), "вариант круга 5 уже считался в прошлых кругах (попытка была бы повтором)"


def test_m_krug5_v_okno_501_tri_goda_pereotbor_polgoda_chestno_na_sinteze():
    """№ 501 (куст, окно последние 3 года, переотбор раз в полгода): окно — три года до даты переотбора, заканчивается раньше бара T;
    подмена цен с T и позже не меняет выбор на датах ≤ T и позиции до T (на каждой из нескольких дат переотбора)."""
    kart = json.loads((KARTOCHKI / "K5_varianty.json").read_text(encoding="utf-8"))["varianty"]
    v = M.normirovat({**kart["501"]["pole"], "ansambl": 5})
    Ts = M.daty_pereotbora(v)
    raznosti = [(b - a).days for a, b in zip(Ts[:-1], Ts[1:])]
    assert 150 <= min(raznosti) and max(raznosti) <= 190, raznosti  # переотбор раз в полгода
    T = Ts[len(Ts) // 2]
    a, b = M.okno_otbora(CH.S.DNI, T, v, None, 20)
    iT = data_v_indeks(CH.S.DNI, T)
    assert b == iT - 1 and 2.9 * 365 <= (pd.Timestamp(CH.S.DNI[b]) - pd.Timestamp(CH.S.DNI[a])).days <= 3.1 * 365  # три года, бар T не входит
    for T in (Ts[0], Ts[len(Ts) // 2], Ts[-1]):
        assert CH.narushenie({**kart["501"]["pole"], "ansambl": 5}, T) is None, T
