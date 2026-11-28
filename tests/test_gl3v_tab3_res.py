"""Р4-TAB3c: резерв гибрида h5/h22 берётся из итога цикла 4 (C4_FULL.md), не константой: h22 = LightGBM, не HAR-J FINAL ((47), (67)); гибрид теста 2019 — из T2019.csv."""
import csv
from types import SimpleNamespace

import pytest

from models_v2.gl3v.tab3 import calc, readers, snap as S, spec, tabs

MD = """# x
## h = 1
итог
## h = 5
**Итог.** **резерв = HAR-C (B0 = H, толкование (47))**: ступени не приняты; М17 full шкалы О 0.6106; цель
## h = 22
**Итог.** **резерв = {m} (B0 = L, толкование (47))**: ступени не приняты; М17 full шкалы О 0.9280; цель
"""


def test_reserve_parsed_from_c4_full_not_constant(tmp_path, monkeypatch):
    for m in ("LightGBM", "HAR-J"):
        p = tmp_path / f"{m}.md"
        p.write_text(MD.format(m=m), encoding="utf-8")
        monkeypatch.setattr(spec, "C4_FULL_MD", p)
        assert S._hyb_res() == {"5": {"model": "HAR-C", "m17": 0.6106}, "22": {"model": m, "m17": 0.928}}


def test_reserve_missing_in_c4_full_is_refused(tmp_path, monkeypatch):
    p = tmp_path / "c4.md"
    p.write_text("## h = 5\n**резерв = HAR-C (B0 М17 full шкалы О 0.6\n", encoding="utf-8")
    monkeypatch.setattr(spec, "C4_FULL_MD", p)
    with pytest.raises(SystemExit):
        S._hyb_res()


def test_hybrid_reserve_follows_snapshot_model():
    snap = {"hyb_res": {"22": {"model": "LightGBM"}}, "fix": {"22": {"versions": [{"model": "HAR-J", "recommended": True, "series_id": "J"},
                                                                               {"model": "LightGBM", "recommended": True, "series_id": "L"}]}}}
    assert S.hybrid_reserve(snap, 22)["series_id"] == "L"  # мутант «резерв h22 = HAR-J» вернул бы «J»


def test_real_hybrid_h22_reserve_equals_lightgbm_row_in_63():
    rows = list(csv.DictReader(open(spec.TAB / "TAB_ITOG_3.8_63.csv", encoding="utf-8")))
    g = {(r["модель"], r["метрика"]): r for r in rows if r["h"] == "22"}
    for met in ("QLIKE (М17)", "RMSE ×10⁴", "MAE ×10⁴"):
        assert g[("Гибрид", met)]["ряд"] == g[("LightGBM", met)]["ряд"] and g[("Гибрид", met)]["значение"] == g[("LightGBM", met)]["значение"]
        assert g[("Гибрид", met)]["ряд"] != g[("HAR-J", met)]["ряд"]
    assert "резерв = LightGBM" in g[("Гибрид", "QLIKE (М17)")]["версия"]


def test_reserve_m17_must_match_c4_full(monkeypatch):
    snap = S.read()
    snap["hyb_res"]["22"]["m17"] = 0.5
    with pytest.raises(SystemExit, match="резерв гибрида h=22"):
        calc.per_h(snap, 22)


def test_hybrid_2019_cells_come_from_t2019_csv_not_full_series():
    t19 = {(r["model"], r["h"], r["tag"]): r for r in readers.rows(spec.INPUT_TABLES["t2019"])}
    rows = {r["столбец"]: r for r in csv.DictReader(open(spec.TAB / "TAB_ITOG_3.5.csv", encoding="utf-8")) if r["строка"] == "Гибрид"}
    for h, tag in ((1, "hyb"), (5, "res"), (22, "res")):
        r = rows[f"H = {h}"]
        assert float(r["итоговый"]) == float(t19[("Гибрид", str(h), tag)]["qlike_m17"]) and "ждёт" not in r["статус"]
    full = {(r["модель"], r["h"], r["метрика"]): r for r in csv.DictReader(open(spec.TAB / "TAB_ITOG_3.8_63.csv", encoding="utf-8"))}
    assert float(rows["H = 1"]["итоговый"]) != round(float(full[("Гибрид", "1", "QLIKE (М17)")]["значение"]), 6)  # мутант «гибрид 2019 из ряда full»
    assert "резерв" in rows["H = 5"]["статус"] and "резерв" in rows["H = 22"]["статус"]


def test_cell19_uses_hybrid_row_known_answer():
    row = {"model": "Гибрид", "version": "резерв = HAR-C", "tag": "res", "h": "5", "n": "4284", "qlike_m17": "0.4050", "note": "копия"}
    inp = SimpleNamespace(t2019=lambda m, h, kinds: row if ("res" in kinds and m == "Гибрид") else None, o=lambda *a: "0,373", r=lambda *a: ("0.3725", "совпало", "A1"))
    c = tabs.cell19(inp, "3.5", "3.6", "Гибрид", "H = 5", "Гибрид", 5)
    assert c["итоговый"] == 0.405 and c["статус"] == "совпало; резерв = HAR-C, расчёта нет" and c["объяснение"] == "копия"


def test_header_of_3_5_names_interpretation_58():
    text = (spec.TAB / "TAB_ITOG_3.5.md").read_text(encoding="utf-8")
    assert "(58)" in text.split("| строка")[0] and "D1 выбрана на dev 2018–2021" in text and "резерв (47)" in text
