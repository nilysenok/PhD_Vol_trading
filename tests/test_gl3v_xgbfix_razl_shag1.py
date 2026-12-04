"""Лист Р, дополнение 04.12 (круг 2): части шага 0 → 1 по числам dev (C1_DEV.md + json решений T2) и факт заглядывания вперёд (135 из 211) — числа читаются из исходных файлов, а не вписаны.
Независимый разбор: свои регулярные выражения, не функции генератора; мутанты — подмена функций источника."""
from __future__ import annotations

import json
import re

import pandas as pd
import pytest

from models_v2.gl3v.xgbfix import razl_run as RUN, razl_shag1 as SH, razl_src as S

ROOT = S.ROOT


def md_rows() -> dict:
    out = {}
    for s in (ROOT / S.C1_DEV).read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| (X0b|X1a|X2a) \(.*?\| ([\d,]+) \|\s*([\d,]+) \|", s)
        if m:
            out[m.group(1)] = float(m.group(3).replace(",", "."))
    return out


def test_chain_numbers_match_independent_parse_of_c1_dev_and_json():
    t = pd.read_csv(RUN.OUT / RUN.FILES["SHAG1"], encoding="utf-8").set_index("ступень")
    js = json.loads((ROOT / S.DEC).read_text(encoding="utf-8"))
    d1 = {"X1a": js["X1a"]["vs_prev"]["X1a"]["D1_new"], "X2a": js["X2a"]["vs_prev"]["X2a"]["D1_new"], "X4a.r2": js["X4"]["vs_prev"]["X4a"]["D1_new"], "X0b": js["X1a"]["vs_prev"]["X1a"]["D1_prev"]}
    for k, v in d1.items():
        assert t.loc[k, "D1 dev"] == pytest.approx(v, abs=1e-12) and abs(t.loc[k, "D1 dev"] - t.loc[k, "D1 dev по C1_DEV.md (4 знака)"]) < 5.5e-5
    assert t.loc["X1a", "изменение D1 к базе"] == pytest.approx(d1["X1a"] - d1["X0b"]) and t.loc["X1a", "изменение D1 к базе"] > 0  # знак: устранение заглядывания на dev ухудшило QLIKE
    assert t.loc["X4a.r2", "изменение D1 к базе"] < 0 and t.loc["X2a", "изменение D1 к базе"] < 0
    lines = (ROOT / S.C1_DEV).read_text(encoding="utf-8").splitlines()
    for k in ("X0b", "X1a", "X2a", "X4a.r2"):
        assert f"{t.loc[k, 'D1 dev по C1_DEV.md (4 знака)']:.4f}".replace(".", ",") in lines[int(t.loc[k, "строка C1_DEV.md"]) - 1]  # номер строки указывает на то самое число


def test_md_has_section_3b_with_scale_and_no_dribit_phrase():
    md = (RUN.OUT / RUN.MD).read_text(encoding="utf-8")
    assert "3б. Справочно: что известно о частях шага 0 → 1" in md and "шкала О" in md and "D1_dev — среднее пяти годовых" in md and "с вкладами лестницы на full" in md
    assert "дробить нечем" not in md and "гипотеза H-1" not in md and "H-1" not in md  # фраза заменена точной, гипотеза — фактом


def test_leak_fact_from_report_and_in_nodes_csv_and_md():
    f = S.leak_facts()
    txt = (ROOT / S.LEAK_DOC).read_text(encoding="utf-8").splitlines()
    m = re.search(r"утечки в (\d+) из (\d+) внешних", txt[0])
    assert (f["leaky"], f["total"]) == (int(m.group(1)), int(m.group(2))) == (135, 211)
    u = pd.read_csv(RUN.OUT / RUN.FILES["UZLY"], encoding="utf-8", dtype=str)
    row = u[u["узел"] == "1"].iloc[0]
    assert "135 из 211" in " ".join(row.astype(str)) and "H-1" not in " ".join(u.astype(str).values.ravel())
    z = pd.read_csv(RUN.OUT / RUN.FILES["ZAGLYAD"], encoding="utf-8")
    assert z["значение"].astype(str).tolist()[:2] == ["135", "211"] and z["источник (путь:строки)"].iloc[0].endswith(":1")


def test_neutral_line_in_conclusions_about_step_0_to_1():
    md = (RUN.OUT / RUN.MD).read_text(encoding="utf-8")
    assert "шаг 0 → 1 включает и устранение заглядывания вперёд" in md and "и три остальных изменения" in md and "не измерено" in md


def test_mutants_leak_summary_missing_and_substituted_chain_number_are_refused(monkeypatch):
    with pytest.raises(LookupError):
        S.leak_facts(["нет вывода", "x"])  # нет строки «утечки в N из M» — отказ, не подстановка
    ok = pd.read_csv(RUN.OUT / RUN.FILES["M17"], encoding="utf-8")
    real = S.c1_dev_cells()
    monkeypatch.setattr(S, "c1_dev_cells", lambda: {**real, "X2a": (real["X2a"][0] + 0.01, real["X2a"][1])})  # число в md разошлось с json
    with pytest.raises(LookupError):
        SH.table(ok)
