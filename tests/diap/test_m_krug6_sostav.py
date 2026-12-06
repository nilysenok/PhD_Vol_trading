"""M10a: состав круга 6 — `kartochki/K6_varianty.json` против карточки `K6.md` и строк разведки `m_razvedka_sosedi.csv`.
Тест не зависит от данных круга: хэши записаны в карточке до счёта (K6.md), таблица разведки читается как справка."""
import csv
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_krug as K  # noqa: E402
import m_otbor as M  # noqa: E402

DIAP = Path(__file__).resolve().parents[2] / "docs" / "plany" / "diap"
# номер → (стратегия, строка разведки, хэш из карточки K6.md)
SOSTAV = {"601": ("S6", "R5-02", "19ff99dbf8ec0e48"), "602": ("S6", "R5-03", "5a71633de717609b"), "603": ("S6", "R5-04", "9731f942a2f97723"),
          "604": ("S6", "R5-05", "323c4192d7269790"), "605": ("S5", "R5-9", "5284a48928d8e35a"), "606": ("S6", "R5-10", "3feb1e34222a1fb4")}


def spisok(kart=None):
    return K.spisok_variantov(kart or K.zagruzit_kartochku("K6"))


def test_m_krug6_shest_variantov_s6_pyat_s5_odin():
    sp = spisok()
    assert [(n, s) for n, s, _, _ in sp] == [(n, SOSTAV[n][0]) for n in sorted(SOSTAV)]
    assert sum(s == "S6" for _, s, _, _ in sp) == 5 and sum(s == "S5" for _, s, _, _ in sp) == 1


def test_m_krug6_hashi_kak_v_kartochke():
    assert {n: h for n, _, _, h in spisok()} == {n: x[2] for n, x in SOSTAV.items()}
    assert re.search("19ff99dbf8ec0e48", (DIAP / "kartochki" / "K6.md").read_text(encoding="utf-8"))  # карточка называет те же хэши


def test_m_krug6_hashi_kak_v_razvedke():
    with open(DIAP / "tables" / "m_razvedka_sosedi.csv", encoding="utf-8", newline="") as f:
        razv = {r["variant"]: (r["strategiya"], r["hash"]) for r in csv.DictReader(f)}
    for n, (s, imya, h) in SOSTAV.items():
        assert razv[imya] == (s, h), n


def test_m_krug6_uzkaya_setka_nesyot_uslovie_k1():
    kart, k1 = K.zagruzit_kartochku("K6"), K.zagruzit_kartochku("K1")
    assert kart["uzkaya_S5"] == k1["uzkaya_S5"] and kart["uzkaya_S6"] == k1["uzkaya_S6"]
    uzkie = {n: v for n, _, v, _ in spisok() if n in ("605", "606")}
    assert all(v["setka"] == "uzkaya" and v["setka_uslovie"] for v in uzkie.values())


def test_m_krug6_myutaciya_pole_menyaet_hash():
    """Подложенная ошибка: ансамбль 20 → 10 у № 601, «полгода» → «квартал» у № 603, потеря условия узкой сетки у № 605 — хэш меняется."""
    kart = K.zagruzit_kartochku("K6")
    po_nomeru = {n: h for n, _, _, h in spisok(kart)}
    for n, pole, znachenie in (("601", "ansambl", 10), ("603", "pereotbor", "kvartal")):
        kopiya = K.zagruzit_kartochku("K6")
        kopiya["varianty"][n]["pole"][pole] = znachenie
        assert {n2: h for n2, _, _, h in spisok(kopiya)}[n] != po_nomeru[n]
    kopiya = K.zagruzit_kartochku("K6")
    kopiya["uzkaya_S5"] = {**kopiya["uzkaya_S5"], "rm.max_hold": [5]}
    assert {n2: h for n2, _, _, h in spisok(kopiya)}["605"] != po_nomeru["605"]


def test_m_krug6_polya_normiruyutsya_bez_oshibok():
    for n, s, v, h in spisok():
        assert v["strategiya"] == s and v["kriterij"] == "dohodnost_k_prosadke" and v["ansambl_po_raznym_ryadam"] is True, n
        assert h == M.hash_opisaniya(v)


@pytest.mark.parametrize("nomer", sorted(SOSTAV))
def test_m_krug6_nomer_ne_povtoryaet_krugi_1_5(nomer):
    """Хэш варианта нового круга не стоит в реестре кругов 1–5 (повтор дал бы «второго» варианта без новой попытки)."""
    with open(DIAP / "reestr_popytok.csv", encoding="utf-8", newline="") as f:
        starye = {r["hash"] for r in csv.DictReader(f) if r.get("krug") in {"1", "2", "3", "4", "5"}}
    assert SOSTAV[nomer][2] not in starye
