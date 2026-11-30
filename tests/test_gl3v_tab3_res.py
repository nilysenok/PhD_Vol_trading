"""Р4-TAB3c → Р7-T8b (выпуск FIX R8): канал гибрида берётся из блока `hybrid` манифеста FIX, а не резерв из итога цикла 4 (`C4_FULL.md`, (47), (67)); гибрид теста 2019 — из T2019.csv."""
import csv
import json
from types import SimpleNamespace

import pytest

from models_v2.gl3v.tab3 import calc, readers, snap as S, spec, tabs

FIX = spec.DOCS / "FIX"


def block(h: int) -> dict:
    return json.loads((FIX / f"FIX_h{h}.json").read_text(encoding="utf-8"))["hybrid"]


@pytest.mark.parametrize("h", [1, 5, 22])
def test_snapshot_hybrid_channel_is_manifest_block_not_c4_full_table(h):
    """Р7-W8, R8: канал гибрида в снимке — блок `hybrid` манифеста (id, ступень, ряд, числа); итог цикла 4 `C4_FULL.md` и «резерв» из него (`_hyb_res`, `hybrid_reserve`) не читаются."""
    d = json.loads((FIX / f"FIX_h{h}.json").read_text(encoding="utf-8"))
    got = S._hyb(d, h)
    hb = d["hybrid"]
    assert (got["id"], got["stage"], got["m17_full"], got["m17_full_b0"]) == (hb["id"], hb["stage"], hb["numbers"]["m17_full"], hb["numbers"]["m17_full_b0"])
    assert got["files"] == [p for p in hb["series"] if p.endswith(".parquet")] and got["files"]
    snap = S.read()
    assert "hyb_res" not in snap and not any("C4_FULL" in k for k in snap["inputs"]) and not hasattr(spec, "C4_FULL_MD") and not hasattr(S, "hybrid_reserve")
    assert snap[f"hyb_h{h}"]["id"] == hb["id"]


def test_missing_hybrid_block_or_frame_or_series_is_refused():
    d = json.loads((FIX / "FIX_h5.json").read_text(encoding="utf-8"))
    for mut in ({k: v for k, v in d.items() if k != "hybrid"}, {**d, "hybrid": {k: v for k, v in d["hybrid"].items() if k != "frame"}},
                {**d, "hybrid": {**d["hybrid"], "series": [p for p in d["hybrid"]["series"] if not p.endswith(".parquet")]}}):
        with pytest.raises(SystemExit):
            S._hyb(mut, 5)


def test_real_hybrid_h22_is_channel_row_in_63_not_lightgbm_reserve():
    rows = list(csv.DictReader(open(spec.TAB / "TAB_ITOG_3.8_63.csv", encoding="utf-8")))
    g = {(r["модель"], r["метрика"]): r for r in rows if r["h"] == "22"}
    for met in ("QLIKE (М17)", "RMSE ×10⁴", "MAE ×10⁴"):
        assert g[("Гибрид", met)]["ряд"] == block(22)["id"] and g[("Гибрид", met)]["ряд"] != g[("LightGBM", met)]["ряд"]  # R8: канал M22, а не копия ряда резерва
        assert g[("Гибрид", met)]["значение"] != g[("LightGBM", met)]["значение"] and g[("Гибрид", met)]["ряд"] != g[("HAR-J", met)]["ряд"]
    assert "резерв" not in g[("Гибрид", "QLIKE (М17)")]["версия"]


def test_per_h_hybrid_needs_no_reserve_key():
    snap = S.read()
    assert "hyb_res" not in snap
    assert calc.per_h(snap, 22)["rows_main4"]  # гибрид строится из блока канала; ключа резерва в снимке нет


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
