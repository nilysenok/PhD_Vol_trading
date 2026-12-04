"""Лист Р, G1b закрыт 04.12.2026: узлы 1–3 читаются из текущего входа; воспроизведение записанных чисел; лестницы на общих строках; различия шагов по служебным файлам рядов.

Ряды читаются из `data/regen/gl3v` (текущий вход), отсутствие ряда — красный тест (не пропуск, № 224 г). Мутанты — копия `razl_build.py` внутри пакета (относительные импорты работают).
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.xgbfix import razl_build as B, razl_data as D, razl_files as F, razl_run as RUN

ROOT = D.ROOT


def test_g1b_recorded_numbers_of_nodes_1_3_reproduce_to_4_digits():
    r = pd.read_csv(RUN.OUT / "RAZL_VOSPR.csv")
    for key, var, rec in (("T2FULLR2", "без КЛ", 0.8094), ("KVR2", "КЛ1", 0.6321), ("D1", "КЛ1", 0.6239)):
        row = r[(r["ряд"] == key) & (r["вариант"] == var) & (r["окно"] == "full") & (r["метрика"] == "М17")].iloc[0]
        assert round(float(row["пересчитано"]), 4) == rec and row["сошлось"] == "да", (key, var)
    assert (r["сошлось"] == "да").all()  # ни «нет», ни «ряда нет в копии»
    kl4 = r[(r["ряд"] == "T2FULLR2") & r["вариант"].str.startswith("КЛ4")]
    assert len(kl4) == 2 and (kl4["сошлось"] == "да").all()  # записанная у версии калибровка пересчитана своей графой


def test_all_eight_nodes_in_files_common_rows_equal_own_rows_and_no_merged_steps():
    u = pd.read_csv(RUN.OUT / "RAZL_UZLY.csv", dtype=str)
    assert len(u) == 8 and (u["ряд есть в копии"] == "да").all()
    m = pd.read_csv(RUN.OUT / "RAZL_M17.csv")
    # до/после подключения узлов 1–3: пересечение ключей не изменилось, значения узлов 0, 4–6 равны своим собственным (нулевое смещение на общих строках)
    assert (m["строк общих"] == m["строк своих"]).all() and ((m["М17 общие"] - m["М17 свои"]).abs() < 1e-12).all()
    v = pd.read_csv(RUN.OUT / "RAZL_VKLAD.csv")
    assert v["объединены (ряда нет)"].isna().all()
    a = v[v["лестница"].str.startswith("A") & (v["окно"] == "full")]
    assert list(zip(a["от узла"], a["к узлу"])) == [(i, i + 1) for i in range(7)]
    b = v[v["лестница"].str.startswith("B") & (v["окно"] == "full")]
    assert list(zip(b["от узла"], b["к узлу"])) == [(0, 0)] + [(i, i + 1) for i in range(7)]
    assert (v["невязка тождества"].abs() < 1e-9).all()
    assert round(float(a.iloc[0]["М17 к"]), 4) == 0.8094  # узел 1 без КЛ, не КЛ4 (0,7327)
    assert "ряда нет" not in (RUN.OUT / RUN.MD).read_text(encoding="utf-8")


def test_kl4_row_does_not_leak_into_ladders_mutant_caught(tmp_path):
    m17 = pd.read_csv(RUN.OUT / "RAZL_M17.csv")
    assert m17["вариант"].str.startswith("КЛ4").sum() == 4  # узел 1, четыре окна
    good = B.vklad_table(m17, list(range(8)))
    assert round(float(good[(good["окно"] == "full") & good["лестница"].str.startswith("A")].iloc[0]["М17 к"]), 4) == 0.8094
    src = Path(B.__file__).read_text(encoding="utf-8")
    old = ' & m17tab["вариант"].isin([KL["raw"], KL["kl1"]])]'
    assert src.count(old) == 1
    p = tmp_path / "razl_build_mut.py"
    p.write_text(src.replace(old, "]"), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("models_v2.gl3v.xgbfix.razl_build_mut", p)
    mut = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mut)
    bad = mut.vklad_table(m17, list(range(8)))
    assert round(float(bad[(bad["окно"] == "full") & bad["лестница"].str.startswith("A")].iloc[0]["М17 к"]), 4) != 0.8094  # КЛ4 затёрла бы узел 1; тождество при этом цело, ловит только значение


def test_service_file_diffs_of_steps_and_two_changes_mutant(monkeypatch):
    body = lambda s: s.split(": ", 1)[1]  # noqa: E731 — после заголовка («… → …:»)
    assert "cols8 False → True" in F.diff_text(2) and body(F.diff_text(2)).count("→") == 1  # узел 2: ровно одно отличие spec
    d3 = F.diff_text(3)
    assert "max_depth 6 → 1" in d3 and body(d3).split("; потолок")[0].count("→") == 1  # узел 3: единственное отличие HP — глубина
    d4 = F.diff_text(4)
    assert "HP: без отличий" in d4 and "1000 → 200" in d4 and "jump_annualized" in d4 and "добавлены нет" in d4
    d5, d6 = F.diff_text(5), F.diff_text(6)
    assert "HP: без отличий" in d5 and "отбор верхних 5" in d5 and "добавлены нет" in d5
    assert all(x in d6 for x in ("jump_lag1", "jump_lag5", "jump_lag22")) and "HP: без отличий" in d6
    assert F.diff_text(0) == "" and F.diff_text(7) == ""
    orig = F.load

    def two(rel):
        j = orig(rel)
        if rel == F.SERVICE["D1"]:
            j["hp"] = {**j["hp"], "learning_rate": 0.05}  # подложенное второе изменение у узла 3
        return j

    monkeypatch.setattr(F, "load", two)
    assert "learning_rate 0.04 → 0.05" in F.diff_text(3) and body(F.diff_text(3)).split("; потолок")[0].count("→") == 2


def test_trees_of_nodes_match_independent_sources():
    s2 = (ROOT / "docs/otchety/gl3v/T2/S2/S2_FULL.md").read_text(encoding="utf-8")
    for key, vid in (("KVR2", "T2U.Kv.r2"), ("D1", "T2S2.D1")):
        line = next(x for x in s2.splitlines() if re.match(rf"\| {re.escape(vid)} \| (база|принята) \|", x))
        mean, lo, hi = re.search(r"(\d+\.\d) \((\d+)–(\d+)\)", line).groups()
        t = list(F.series_trees(key).values())
        assert len(t) == 27 and (round(sum(t) / len(t), 1), min(t), max(t)) == (float(mean), int(lo), int(hi)), key
    meta = F.load(F.META["T2FULLR2"])  # узел 1: число деревьев по служебному json (годы до 2025) = столбец trees рядов
    from_meta = [v for s in meta["seeds"].values() for y, v in s["trees"].items() if int(y) <= 2025]
    assert sorted(from_meta) == sorted(F.series_trees("T2FULLR2").values())


def test_input_does_not_materialize_rows_after_2025():
    for k in ("T2FULLR2", "KVR2", "D1"):
        for fr in D.raw(k):
            assert fr["date"].max() <= pd.Timestamp("2025-12-31")
