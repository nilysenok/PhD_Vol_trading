"""Лист Р: файлы разложения и проекта таблицы 2.8 — md из csv, `--check` не пишет, подмены ловятся, у каждой ячейки есть источник."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.xgbfix import razl_data as D, razl_doc as DOC, razl_run as RUN, tabl28_build as TB, tabl28_run as TR

ROOT = D.ROOT
KEYS = ("PRINT", "T2FULLR2", "KVR2", "D1", "K2", "I5", "XL6")  # ряды всех узлов 0–7: читаются из текущего входа, отсутствие — красный, не пропуск (№ 224 г)


def snap(d: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir()) if p.is_file()}


def test_all_node_series_present_in_current_input():
    assert {k: D.available(k) for k in KEYS} == {k: True for k in KEYS}, {k: D.missing(k) for k in KEYS if not D.available(k)}


def test_word_sign_and_mutant(tmp_path):
    assert (DOC.word(-0.1), DOC.word(0.1), DOC.word(0.0)) == ("лучше", "хуже", "без изменения")
    assert DOC.word(4e-5, True) == DOC.word(-4e-5, True) == "в пределах разброса зёрен" and DOC.word(6e-5) == "хуже" and DOC.word(-6e-5) == "лучше"  # порог — разброс зёрен, не константа
    assert DOC.word(0.0, True) == "без изменения"  # ровно ноль — не «разброс»
    src = Path(DOC.__file__).read_text(encoding="utf-8")
    old = 'return "лучше" if delta < 0 else "хуже"'
    assert old in src
    p = tmp_path / "razl_doc_mut.py"
    mut = src.replace(old, 'return "хуже" if delta < 0 else "лучше"')
    p.write_text(mut.replace("from . import razl_core as C", "from models_v2.gl3v.xgbfix import razl_core as C"), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("razl_doc_mut", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    T, text = RUN.read_all(RUN.OUT), (RUN.OUT / RUN.MD).read_text(encoding="utf-8")
    assert DOC.build_md(T) + "\n" == text
    assert m.build_md(T) + "\n" != text  # мутант слов «лучше/хуже» даёт иной md — сверка файла его ловит


def test_md_is_built_from_csv_and_substitution_caught(tmp_path):
    shutil.copytree(RUN.OUT, tmp_path / "r")
    out = tmp_path / "r"
    assert RUN.check(out) == []
    md = out / RUN.MD
    txt = md.read_text(encoding="utf-8")
    md.write_text(txt.replace("0,6228", "0,6229", 1), encoding="utf-8")  # подменённое число
    assert any("не равен сборке из csv" in b for b in RUN.check(out))
    md.write_text(txt.replace("лучше", "хуже", 1), encoding="utf-8")  # перевёрнутое слово
    assert any("не равен сборке из csv" in b for b in RUN.check(out))
    md.write_text(txt, encoding="utf-8")
    v = out / "RAZL_VKLAD.csv"
    t = pd.read_csv(v)
    t.loc[0, "вклад ΔQLIKE"] += 0.001  # подмена числа в csv: не равно пересборке из рядов
    t.to_csv(v, index=False)
    assert any("RAZL_VKLAD.csv" in b for b in RUN.check(out))


def test_check_writes_nothing_and_unknown_flag_refuses():
    before = snap(RUN.OUT), snap(TR.OUT)
    assert RUN.main(["--check"]) == 0 and TR.main(["--check"]) == 0
    assert RUN.main(["--help"]) == 2 and TR.main(["--chek"]) == 2 and RUN.main([]) == 2  # неизвестный флаг — отказ без записи
    assert (snap(RUN.OUT), snap(TR.OUT)) == before


def test_g1_g2_numbers_in_files():
    v = pd.read_csv(RUN.OUT / "RAZL_VKLAD.csv")
    a = v[(v["окно"] == "full") & v["лестница"].str.startswith("A")]
    assert abs(a["вклад ΔQLIKE"].sum() - a["полный путь"].iloc[0]) < 1e-9 and (a["невязка тождества"].abs() < 1e-9).all()
    r = pd.read_csv(RUN.OUT / "RAZL_VOSPR.csv")
    for key, var, win, rec in (("I5", "КЛ1", "full", 0.623009), ("XL6", "КЛ1", "full", 0.6228)):
        row = r[(r["ряд"] == key) & (r["вариант"] == var) & (r["окно"] == win) & (r["метрика"] == "М17")].iloc[0]
        assert round(row["пересчитано"], 4) == round(rec, 4) == round(float(row["записано"]), 4)
    assert (r["сошлось"] != "нет").all()  # ни одно записанное число не разошлось


def test_target_of_print_series_equals_project_series():
    c = pd.read_csv(RUN.OUT / "RAZL_CEL.csv")
    assert (c["совпадает"] == "да").all() and (c["общих"] == c["строк у печатного"]).all()


# ---- таблица 2.8 ----
def test_tabl28_known_values_from_independent_json():
    T = pd.read_csv(TR.OUT / TR.CSV, dtype=str, keep_default_na=False)
    for h, jp, ptxt in ((1, "UPR8/UPR8.XG1.I120_dev_s42.json", "max_depth"), (5, "LEST/XG5/LEST.XG5.XL6_dev_s42.json", "max_depth"), (22, "UPR8/UPR8.XG22.L6_dev_s42.json", "max_depth")):
        hp = json.loads((ROOT / "data/regen/gl3v" / jp).read_text(encoding="utf-8"))["hp"]
        orig = json.loads((ROOT / f"moex_volatility/models/xgboost/params_h{h}.json").read_text(encoding="utf-8"))
        row = T[(T["h"] == str(h)) & (T["параметр"] == ptxt)].iloc[0]
        assert row["итоговая: значение"] == str(hp["max_depth"]) and row["исходная: значение"] == str(orig["max_depth"])
    row = T[(T["h"] == "5") & (T["параметр"] == "reg_alpha")].iloc[0]
    assert row["исходная в диапазоне docx"] == "нет" and row["диапазон поиска в диссертации (docx 2.6)"] == "0-1.0"  # α печатного ряда 6,07 вне сетки docx


def test_tabl28_every_cell_has_existing_source_and_mutants_caught():
    T = TB.build()
    assert TB.missing_sources(T) == []
    bad = T.copy()
    bad.loc[3, "итоговая: источник"] = "data/regen/gl3v/нет_такого_файла.json#hp"
    assert TB.missing_sources(bad)
    bad = T.copy()
    bad.loc[5, "исходная: источник"] = ""
    assert TB.missing_sources(bad)
    bad = T.copy()
    bad.loc[0, "диапазон: источник"] = ""
    assert TB.missing_sources(bad)
    assert TB.in_range("8", "3-8") == "да" and TB.in_range("10", "3-8") == "нет" and TB.in_range("x", "3-8") == "—"


def test_tabl28_refuses_write_without_source(tmp_path, monkeypatch):
    real = TB.build()
    real.loc[2, "итоговая: источник"] = "нет/такого.json"
    monkeypatch.setattr(TB, "build", lambda: real)
    with pytest.raises(SystemExit):
        TR.write(tmp_path / "t")
    assert not (tmp_path / "t").exists()  # отказ до записи


def test_tabl28_check_catches_substitution(tmp_path):
    out = tmp_path / "t"
    shutil.copytree(TR.OUT, out)
    assert TR.check(out) == []
    md = out / TR.MD
    md.write_text(md.read_text(encoding="utf-8").replace("| 4 |", "| 5 |", 1), encoding="utf-8")
    assert TR.check(out)
