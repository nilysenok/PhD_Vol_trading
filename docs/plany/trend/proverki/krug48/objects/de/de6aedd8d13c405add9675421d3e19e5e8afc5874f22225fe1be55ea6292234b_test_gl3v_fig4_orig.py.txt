"""Р4-FIG: первоначальные числа рисунков из ISHODNYE — безопасное вычисление выражений, известный ответ на строках диссертации."""
from __future__ import annotations

import pytest

from models_v2.gl3v.fig4 import orig


@pytest.mark.parametrize("expr,want", [("0.5", 0.5), ("(0.5+0.25)/2", 0.375), ("-1+3*2", 5.0), (" 2 ", 2.0)])
def test_safe_eval_known_answers(expr, want):
    assert orig.safe_eval(expr) == pytest.approx(want)


@pytest.mark.parametrize("expr", ["__import__('os')", "1 if 2 else 3", "a+1", "2**3", "[1]"])
def test_safe_eval_refuses_anything_but_arithmetic(expr):
    with pytest.raises((ValueError, SyntaxError)):
        orig.safe_eval(expr)


def test_real_ishodnye_known_cells():
    o = orig.load()
    assert o["3.7"]["Гибрид"][2022] == pytest.approx(0.655) and o["3.7"]["HAR-J"][2022] == pytest.approx(1.307)
    assert o["3.5"]["Бустинг"][1] == pytest.approx((0.277 + 0.290) / 2)  # выражение усреднения из скрипта, не готовое число
    assert o["3.6"]["GJR-GARCH"][22] == pytest.approx(0.601) and o["3.1"]["H=1"] == {"HAR-J": 0.3052, "GJR-GARCH": 0.5006}
    assert set(o) == {f"3.{i}" for i in range(1, 10)}
    assert all(len(v) == 9 for n in ("3.7", "3.8", "3.9") for v in o[n].values())  # девять лет у каждой модели


def test_swapped_model_rename_is_caught():
    """Мутант «GARCH-GJR не переименован»: ключ имени проекта обязан существовать."""
    assert "GARCH-GJR" not in orig.load()["3.6"] and "GJR-GARCH" in orig.load()["3.6"]
