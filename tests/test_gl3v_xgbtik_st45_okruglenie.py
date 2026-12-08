"""Тесты листа ЗК-Л4, дефект 1: четыре знака в приложении и описании берутся от точного значения, а не от шести знаков csv (двойное округление: 0.372550 при точном 0,372550190 → 0,3726).
Независимый оракул: строки таблиц документа (4 знака, запятая) против строк md-документов-источников (`STROKI_SRAVNENIYA.md`, `TIKERY.md`, `PO_GODAM.md`, …); разбор md — свой, без кода построителей.
В сеть тест не ходит, данные после 27.02.2026 не читаются."""
from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal

import pytest
import test_gl3v_xgbtik_st40_helpers as H40
import test_gl3v_xgbtik_st44_helpers as H44

from models_v2.gl3v.xgbtik import st40_exact as X
from models_v2.gl3v.xgbtik.consts import DOC
from models_v2.gl3v.xgbtik.st40_src import num, rows as raw_rows

SRC_MD = ("itog_x026/TIKERY.md", "itog_x026/PO_GODAM.md", "itog_x026/PERIOD2.md", "itog_x026/SRAVNENIE_K14.md", "itog_x026/VKLAD.md", "zakrytie/TRI_STROKI.md", "zakrytie/STROKI_SRAVNENIYA.md")
TOK = re.compile(r"(?<![\d,])[-+]?\d,\d{4}(?![\d,])")


def lines4(text: str) -> list:
    """[(номер, строка, Counter 4-значных чисел без знака)] для строк, где такие числа есть."""
    rows = [(i, ln, Counter(x.lstrip("+-") for x in TOK.findall(ln))) for i, ln in enumerate(text.splitlines(), 1)]
    return [r for r in rows if r[2]]


def source_lines() -> list:
    return [x for p in SRC_MD for x in lines4((DOC / p).read_text(encoding="utf-8"))]


def unmatched(text: str, src: list) -> tuple:
    """(сверено ячеек, [строки без строки-источника]): строка таблицы сверена, если в одной строке md-источника есть все её 4-значные числа."""
    ok, bad = 0, []
    for i, ln, t in lines4(text):
        if sum(t.values()) < 2:
            continue
        if any(not (t - s[2]) for s in src):
            ok += sum(t.values())
        else:
            bad.append(ln)
    return ok, bad


def part(t: str, n: int) -> str:
    m = re.search(rf"\n## {n}\. .*?(?=\n## \d+\. |\Z)", t, re.S)
    return m.group(0)


def strict_texts() -> dict:
    """Части, где каждая строка таблицы имеет строку-источник в md: приложение 2, 3, 4; описание 5.5 и 5.8."""
    pr, op = H44.text(), H40.text()
    return {f"приложение, часть {n}": part(pr, n) for n in (2, 3, 4)} | {"описание 5.5": H40.section(op, "### 5.5.", "### 5.6."), "описание 5.8": H40.section(op, "### 5.8.", "## 6.")}


def test_loader_gives_value_that_rounds_like_the_source_doc():
    """Причина: csv хранит 6 знаков, 0.372550 / 0.651050 / 0.676050 — «ровно середина»; до правки четыре знака шли от неё (0,3725 / 0,6511 / 0,6761), а источники дают 0,3726 / 0,6510 / 0,6760."""
    tk = {(r["h"], r["bumaga"]): r for r in H44.DOC.rows("tikery")}
    st = {(r["blok"], r["stroka"], r["h"]): r for r in H44.DOC.rows("stroki")}
    assert f"{num(tk[('1', 'VTBR')]['full_k14']):.4f}" == "0.6510"
    assert f"{num(tk[('5', 'MTLR')]['full_k14']):.4f}" == "0.6760"
    assert f"{num(st[('v', 'как была', '5')]['t2019']):.4f}" == "0.3726"


def test_six_digits_of_csv_are_not_changed_by_the_fix():
    for key in ("tikery", "stroki"):
        raw = raw_rows(H44.DOC.path(key))
        for a, b in zip(raw, H44.DOC.rows(key)):
            for k in a:
                if k in X.COLS[key]:
                    assert f"{num(b[k]):.6f}" == a[k], (key, k, a[k], b[k])
                else:
                    assert a[k] == b[k]


def test_three_wrong_cells_are_gone_from_documents():
    pr, op = H44.text(), H40.text()
    row = re.search(r"^h5 +0,6721 +0,6726 +(\S+) +0,3799", pr, re.M)
    assert row and row.group(1) == "0,3726"
    assert re.search(r"^VTBR +0,4710 +0,6510 ", pr, re.M) and re.search(r"^MTLR +0,6411 +0,6760 ", pr, re.M)
    assert re.search(r"^h5 +0,6721 +0,6726 +0,3726 +0,3799", op, re.M)
    assert not re.search(r"^h5 +0,6721 +0,6726 +0,3725", pr + op, re.M)
    assert not re.search(r"^(VTBR +0,4710 +0,6511|MTLR +0,6411 +0,6761)", pr, re.M)


def test_every_table_cell_equals_source_document():
    src, total = source_lines(), 0
    for name, t in strict_texts().items():
        ok, bad = unmatched(t, src)
        assert bad == [], (name, bad[:5])
        total += ok
    assert total > 400, total
    print(f"сверено ячеек: {total}")


def test_mutant_double_rounded_cell_is_caught():
    src = source_lines()
    for name, t in strict_texts().items():
        for old, new in (("0,6510", "0,6511"), ("0,6760", "0,6761"), ("0,3726", "0,3725")):
            if old in t:
                assert unmatched(t.replace(old, new, 1), src)[1], (name, old)


def test_oracle_is_not_vacuous_on_empty_or_foreign_text():
    assert unmatched("", source_lines()) == (0, [])
    assert unmatched("a 0,1111 0,2222", source_lines())[1]


def test_nudge_goes_to_the_side_of_the_exact_value():
    assert X.nudge("0.372550", "0,3726") == "0.3725501"
    assert X.nudge("0.651050", "0,6510") == "0.6510499"
    assert X.nudge("0.651050", "0,6510") != "0.651050"
    assert Decimal(X.nudge("0.372550", "0,3726")).quantize(Decimal("0.000001")) == Decimal("0.372550")  # шесть знаков те же
    with pytest.raises(ValueError):
        X.nudge("0.651050", "0,6512")  # источник не согласован с csv


def test_only_half_way_cells_are_touched():
    assert not X.is_tie("0.651049") and not X.is_tie("0.651051") and not X.is_tie("0.6510") and X.is_tie("0.651050") and X.is_tie("1.000050")
