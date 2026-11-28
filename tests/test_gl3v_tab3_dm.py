"""Р4-TAB3c: табл. 3.7 (DM) — из STAT/FINAL_ZH1.csv и FINAL_ZH2.csv (снимок с sha), не из DM_TEKUSHCHIE.csv; резерв h5/h22 — «недостаточно данных» (66)."""
import csv
from types import SimpleNamespace

import pytest

from models_v2.gl3v.tab3 import readers, snap as S, spec, tabs_full

HEAD = ("family,window,h,hyp,hybrid,base,T,lag,n_rows,m17_new,m17_base,delta_pct,dm_hln,p1,p_holm,p_boot,p_boot_holm,status_raw,status,reserve,note").split(",")


def _row(**kw):
    r = dict.fromkeys(HEAD, "")
    r.update(family="main", window="full", h="1", hyp="H1.4", hybrid="T4C4K.F: D1", base="HAR-J: T1 (KL1)", T="2325", n_rows="39488", m17_new="0.37", m17_base="0.38",
             delta_pct="2.5", dm_hln="1.23456", p1="0.2", p_holm="0.6", p_boot="0.21", status_raw="не подтверждена", status="не подтверждена", reserve="нет")
    r.update(kw)
    return r


def test_known_answer_h1_computed_and_h5_reserve_marked():
    inp = SimpleNamespace(final=[_row(), _row(h="5", hybrid="резерв = HAR-C (ступени не приняты)", reserve="да", status="недостаточно данных", status_raw="не подтверждена"),
                                 _row(window="dev", h="22", p1="0.001")])
    out = tabs_full.dm_final(inp)
    assert len(out) == 2  # окно dev не входит
    a, b = out
    assert a["итоговый"] == "1,235 / 0,2 / 0,6 / 0,21" and a["статус"] == "не подтверждена" and a["n"] == "39488"
    assert b["статус"] == "резерв = HAR-C, гипотеза: недостаточно данных" and "статус до решения о резерве: не подтверждена" in b["объяснение"]
    assert "FINAL_ZH1.csv" in a["источник"]


def test_identical_series_dm_is_marked_undefined_not_zero():
    out = tabs_full.dm_final(SimpleNamespace(final=[_row(h="22", dm_hln="", p1="1", p_holm="1", p_boot="1", reserve="да", hybrid="резерв = LightGBM (x)")]))
    assert out[0]["итоговый"].startswith("не определён / 1")


def test_real_table_values_equal_final_files_and_old_source_not_used():
    final = [r for f in ("zh1", "zh2") for r in readers.rows(spec.INPUT_TABLES[f]) if r["window"] == "full"]
    got = {(r["строка"], r["источник"].split(" (")[0]): r for r in csv.DictReader(open(spec.TAB / "TAB_ITOG_3.7.csv", encoding="utf-8")) if r["строка"][0] == "h" and r["строка"][1] == "="
           and r["источник"].startswith("STAT/FINAL")}
    assert len(got) == len(final) == 18
    for x in final:
        row = next(r for r in got.values() if r["источник"].endswith(f"({x['hyp']})") and r["строка"].startswith(f"h={x['h']}:"))
        assert row["итоговый"] == f"{_f(x['dm_hln'])} / {_f(x['p1'])} / {_f(x['p_holm'])} / {_f(x['p_boot'])}"
        assert (row["статус"].endswith(x["status"]) and x["reserve"] == "да") or row["статус"] == x["status"]
    assert "DM_TEKUSHCHIE" not in (spec.TAB / "TAB_ITOG_3.7.csv").read_text(encoding="utf-8")
    assert "dm_tek" not in spec.INPUT_TABLES and "DM_TEKUSHCHIE" not in " ".join(map(str, spec.INPUT_TABLES.values()))


def _f(v):
    return "не определён" if v == "" else f"{float(v):.4g}".replace(".", ",")


def test_h1_hybrid_computed_h5_h22_are_reserve_in_real_table():
    rows = [r for r in csv.DictReader(open(spec.TAB / "TAB_ITOG_3.7.csv", encoding="utf-8")) if r["источник"].startswith("STAT/FINAL")]
    assert all("резерв" not in r["статус"] for r in rows if r["строка"].startswith("h=1:"))
    assert all(r["статус"].startswith("резерв = ") and r["статус"].endswith("гипотеза: недостаточно данных") for r in rows if not r["строка"].startswith("h=1:"))


def test_mutation_dm_from_old_file_is_caught(monkeypatch):
    """Мутант: вход DM — прежний DM_TEKUSHCHIE.csv (другая схема, прежние p). Генератор падает на схеме, а не молча берёт старые числа."""
    monkeypatch.setitem(spec.INPUT_TABLES, "zh1", spec.DOCS / "STAT/DM_TEKUSHCHIE.csv")
    inp = readers.Inputs()
    with pytest.raises(KeyError):
        tabs_full.dm_final(inp)


def test_final_files_are_in_snapshot_and_change_names_file():
    snap = S.read()
    for k in ("STAT/FINAL_ZH1.csv", "STAT/FINAL_ZH2.csv"):
        assert f"docs/otchety/gl3v/{k}" in snap["inputs"]
    bad = dict(snap["inputs"])
    bad["docs/otchety/gl3v/STAT/FINAL_ZH1.csv"] = "0" * 64
    assert S.verify({"inputs": bad}) == ["вход изменён после --write: docs/otchety/gl3v/STAT/FINAL_ZH1.csv"]
