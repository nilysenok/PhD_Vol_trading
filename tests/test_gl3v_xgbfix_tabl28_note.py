"""Проект таблицы 2.8: итоговая версия h5 и сноска о сверке листа С (10 из 24 значений params_h*.json вне диапазонов docx 2.6) — числа из csv, пересчёт независимым путём, подмены ловятся."""
from __future__ import annotations

import json
import shutil

import pandas as pd

from models_v2.gl3v.xgbfix import tabl28_build as TB, tabl28_run as TR

ROOT = TB.ROOT


def test_final_versions_per_horizon_in_csv_and_md():
    T = pd.read_csv(TR.OUT / TR.CSV, dtype=str, keep_default_na=False)
    for h, vid in (("1", "UPR8.XG1.I120"), ("5", "LAD.XG5.XL6.К1"), ("22", "UPR8.XG22.L6")):
        assert set(T[T["h"] == h]["итоговая версия"]) == {vid}
        assert f"h{h}: {vid}" in (TR.OUT / TR.MD).read_text(encoding="utf-8")  # круг 2: таблица по параметрам, версии перечислены в шапке


def test_sverka_counts_recomputed_independently_from_params_json_and_docx():
    S = pd.read_csv(TR.OUT / TR.SVERKA, dtype=str, keep_default_na=False)
    rng, out = TB.docx_ranges(), []  # диапазоны — из ISHODNYE.csv, значения — из params json: путь не через csv листа С
    for h in (1, 5, 22):
        oj = json.loads((ROOT / f"moex_volatility/models/xgboost/params_h{h}.json").read_text(encoding="utf-8"))
        out += [(str(h), p) for p in TB.NUM8 if TB.in_range(oj[p], rng[p][0]) == "нет"]
    assert len(S) == 24 and (S["в диапазоне docx"] == "нет").sum() == len(out) == 10
    assert sorted(zip(S[S["в диапазоне docx"] == "нет"]["h"], S[S["в диапазоне docx"] == "нет"]["параметр"])) == sorted(out)
    md = (TR.OUT / TR.MD).read_text(encoding="utf-8")
    assert "10 из 24 числовых значений" in md and TB.SPEC1 in md and TR.SVERKA in md
    assert all(f"h{h} {p} = " in md for h, p in out)


def test_note_numbers_come_from_csv_and_substitution_caught(tmp_path):
    out = tmp_path / "t"
    shutil.copytree(TR.OUT, out)
    assert TR.check(out) == []
    md = out / TR.MD
    txt = md.read_text(encoding="utf-8")
    md.write_text(txt.replace("10 из 24", "9 из 24"), encoding="utf-8")  # подменённое число в сноске
    assert any("не равен сборке из csv" in b for b in TR.check(out))
    md.write_text(txt, encoding="utf-8")
    sv = out / TR.SVERKA
    t = pd.read_csv(sv, dtype=str, keep_default_na=False)
    t.loc[t.index[t["в диапазоне docx"] == "нет"][0], "в диапазоне docx"] = "да"  # подмена признака в выписке
    t.to_csv(sv, index=False)
    assert any(TR.SVERKA in b for b in TR.check(out))


def test_sverka_source_must_exist():
    S = TB.sverka()
    assert TB.sverka_missing(S) == []
    bad = S.copy()
    bad.loc[0, "источник значения"] = "moex_volatility/models/xgboost/нет_такого.json"
    assert TB.sverka_missing(bad)
