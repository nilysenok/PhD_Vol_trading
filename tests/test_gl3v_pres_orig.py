"""Р4-PRES: первоначальные цитаты слайдов дословно есть в своих источниках; битая цитата — отказ сборки."""
from __future__ import annotations

import pytest

from models_v2.gl3v.pres import build
from models_v2.gl3v.pres.src import ORIG, V8, BuildError, Src

NUMS = [n for n, _ in build.SLIDES]


def test_slide_set_is_the_task_set():
    assert NUMS == [3, 4, 5, 6, 7, 13, 14, 16, 24, 25]


@pytest.mark.parametrize("num", NUMS)
def test_every_slide_has_verified_quotes(num):
    src = Src()
    qs = src.quotes(num)
    assert qs
    for rel, q in qs:
        assert q in src.text(rel)


def test_quote_missing_in_source_refuses():
    live = Src().text(V8)
    cut = live.replace("Разработать гибридную модель (HAR-J + бустинг)", "Разработать модель")
    assert cut != live
    with pytest.raises(BuildError, match="дословно"):
        Src(overlay={V8: cut}).quotes(3)


def test_slide_without_quotes_refuses():
    live = Src().text(ORIG)
    without = "\n".join(ln for ln in live.splitlines() if not ln.startswith("16 |"))
    with pytest.raises(BuildError, match="нет цитат"):
        Src(overlay={ORIG: without}).quotes(16)


def test_quotes_shown_in_rendered_slides():
    out = build.render_all(Src())
    for n in NUMS:
        text = out[f"SLAJD_{n}.md"].split("## Новые числа")[0]
        assert "## Первоначальное утверждение" in text and "- «" in text
