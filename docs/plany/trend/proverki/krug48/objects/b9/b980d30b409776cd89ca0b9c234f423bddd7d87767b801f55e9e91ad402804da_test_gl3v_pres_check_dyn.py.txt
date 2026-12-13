"""Р4-PRES: подмена числа во входе ловится в слайде; значение выбирается из текущего входа (не зашито).

Заменяет по смыслу устаревший `test_changed_value_in_input_is_caught_in_slide` (зашитое «0.6415» исчезло после Р4-STATKL).
"""
from __future__ import annotations

import re

import pytest

from models_v2.gl3v.pres import build
from models_v2.gl3v.pres.src import FINAL, Src


@pytest.fixture()
def out(tmp_path):
    build.write(out_dir=tmp_path)
    return tmp_path


def _pick(out) -> str:
    """Число входа вида 0.1234, которое реально напечатано в слайде (в записи с запятой)."""
    live = Src().text(FINAL)
    slides = "\n".join(p.read_text(encoding="utf-8") for p in sorted(out.glob("SLAJD_*.md")))
    for tok in re.findall(r"(?<![\d.])\d\.\d{4}(?!\d)", live):
        if tok.replace(".", ",") in slides or tok in slides:
            return tok
    raise AssertionError("во входе нет числа, напечатанного в слайдах")


def _mutate(live: str, tok: str) -> str:
    fake = tok[:-1] + ("1" if tok[-1] != "1" else "2")
    return live.replace(tok, fake, 1)


def test_value_chosen_from_current_input_is_caught_in_slide(out):
    live = Src().text(FINAL)
    changed = _mutate(live, _pick(out))
    assert changed != live
    probs = build.check(out_dir=out, overlay={FINAL: changed})
    assert any("файл не совпадает" in p and "SLAJD" in p for p in probs)


def test_mutant_check_not_comparing_inputs_is_caught(out, monkeypatch):
    """Мутант: `--check` читает вход с диска, игнорируя подмену, — тест обязан упасть."""
    live = Src().text(FINAL)
    changed = _mutate(live, _pick(out))
    real = build.Src
    monkeypatch.setattr(build, "Src", lambda root=build.ROOT, overlay=None: real(root, None))
    probs = build.check(out_dir=out, overlay={FINAL: changed})
    assert not any("SLAJD" in p for p in probs)  # мутант слеп; основной тест выше на нём краснеет
