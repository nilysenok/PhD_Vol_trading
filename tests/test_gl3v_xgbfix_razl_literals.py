"""Лист Р, дополнение 04.12 (круг 2): в тексте генераторов `razl_*.py`, `tabl28_*.py` нет вписанных чисел, кроме реестра `razl_const` (источник у каждого токена).
Мутанты — копии текста модулей в памяти (импортируемые файлы не меняются): вписанное число из данных ловится сканером."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.xgbfix import razl_const as K, razl_data as D, razl_run as RUN, razl_scan as SC

ROOT = D.ROOT


def test_generators_have_no_unregistered_numbers_in_text():
    assert {m: h for m, h in SC.scan_all().items() if h} == {}


def test_every_registry_token_is_present_in_its_source_and_line_refs_fit():
    for t, p in K.TOKENS.items():
        assert t in (ROOT / p).read_text(encoding="utf-8", errors="ignore"), (t, p)  # токен без опоры в файле — не источник
    for t, p in K.LINES.items():
        assert len((ROOT / p).read_text(encoding="utf-8", errors="ignore").splitlines()) >= int(t), (t, p)
    assert not set(K.TOKENS) & set(K.LINES)


def test_hand_typed_numbers_of_the_old_generators_are_caught():
    old = {"razl_doc.py:116 (КЛ4 в графе)": 'x = "(числа 0,7327 / 0,4134 в `FIX_h5.json`)"', "razl_build.py:153 (печатные М17 и D1)": 'x = [("PRINT", "М17", 0.9187), "0,9555"]',
           "внешние признаки": 'x = "135 из 211 внешних признаков"', "доля пути": 'x = "36,9 % пути"'}
    for what, code in old.items():
        assert SC.unregistered(code), what
    assert SC.unregistered('x = "0,7327"')[0][1] == "0,7327" and SC.unregistered('x = "135 из 211"')[0][1] == "135"


def test_dates_years_sections_and_registered_tokens_are_not_flagged_and_removed_token_is():
    ok = 'x = "dev (t⁺ ≤ 31.12.2021), 2017–2025, таблица 2.6, ## 3б. раздел, зерно 42"'
    assert SC.unregistered(ok) == []
    assert [h[1] for h in SC.unregistered(ok, {k: v for k, v in K.ALLOWED.items() if k != "42"})] == ["42"]  # реестр — единственное разрешение
    assert SC.unregistered('def f():\n    "Число 0,7327 в docstring — не текст отчёта"\n    return 1') == []


def test_scanner_catches_mutants_of_real_modules():
    for mod in ("razl_doc", "razl_build", "tabl28_run"):
        src = (SC.HERE / f"{mod}.py").read_text(encoding="utf-8")
        assert SC.unregistered(src) == []
        bad = src + '\nBAD = "изменение 36,9 % и 0,9187"\n'
        assert [h[1] for h in SC.unregistered(bad)] == ["36,9", "0,9187"], mod


def test_const_85_equals_difference_of_common_rows_full_and_strict():
    m = pd.read_csv(RUN.OUT / RUN.FILES["M17"], encoding="utf-8")
    full, strict = (m[(m["узел"] == 0) & (m["вариант"] == "без КЛ") & (m["окно"] == w)]["строк общих"].iloc[0] for w in ("full", "full_strict"))
    assert str(int(full - strict)) in K.TOKENS  # «85 пар с датой цели в январе 2026» равно разности общих строк
