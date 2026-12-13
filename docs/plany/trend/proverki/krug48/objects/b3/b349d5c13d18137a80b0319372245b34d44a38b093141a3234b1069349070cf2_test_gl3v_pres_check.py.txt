"""Р4-PRES: `--check` — подменённое число в слайде, пропавший файл, изменившийся вход (класс № 178) ловятся; проверка ничего не пишет."""
from __future__ import annotations

import re

import pytest

from models_v2.gl3v.pres import build
from models_v2.gl3v.pres.src import FINAL, Src


@pytest.fixture()
def out(tmp_path):
    build.write(out_dir=tmp_path)
    return tmp_path


def _bump(text: str) -> str:
    """Подменить последнюю цифру первого числа с запятой после раздела «Новые числа» (ячейки, таблицы, формулировка)."""
    head, tail = text.split("## Новые числа", 1)
    tok = re.search(r"\d+,\d+", tail).group(0)
    fake = tok[:-1] + ("1" if tok[-1] != "1" else "2")
    return head + "## Новые числа" + tail.replace(tok, fake, 1)


def test_clean_write_passes_check(out):
    assert build.check(out_dir=out) == []


@pytest.mark.parametrize("name", ["SLAJD_3.md", "SLAJD_7.md", "SLAJD_13.md", "SLAJD_16.md", "SLAJD_25.md"])
def test_substituted_number_in_slide_is_caught(out, name):
    f = out / name
    text = f.read_text(encoding="utf-8")
    f.write_text(_bump(text), encoding="utf-8")
    probs = build.check(out_dir=out)
    assert any(name in p for p in probs)


def test_missing_slide_and_snapshot_are_caught(out):
    (out / "SLAJD_24.md").unlink()
    assert any("SLAJD_24.md" in p for p in build.check(out_dir=out))
    (out / build.SNAP_NAME).unlink()
    assert any("--write" in p for p in build.check(out_dir=out))


def test_changed_input_demands_write(out):
    live = Src().text(FINAL)
    probs = build.check(out_dir=out, overlay={FINAL: live + "\n"})
    assert any("вход изменился" in p and "FINAL_ZH5" in p for p in probs)


def _pick(out) -> str:
    """Число входа вида 0.1234, которое реально напечатано в слайде (с точкой или запятой)."""
    live = Src().text(FINAL)
    slides = "\n".join(p.read_text(encoding="utf-8") for p in sorted(out.glob("SLAJD_*.md")))
    for tok in re.findall(r"(?<![\d.])\d\.\d{4}(?!\d)", live):
        if tok.replace(".", ",") in slides or tok in slides:
            return tok
    raise AssertionError("во входе нет числа, напечатанного в слайдах")


def _mutate(live: str, tok: str) -> str:
    fake = tok[:-1] + ("1" if tok[-1] != "1" else "2")
    return live.replace(tok, fake, 1)


def test_changed_value_in_input_is_caught_in_slide(out):
    live = Src().text(FINAL)
    changed = _mutate(live, _pick(out))
    assert changed != live
    probs = build.check(out_dir=out, overlay={FINAL: changed})
    assert any("SLAJD" in p for p in probs)


def test_mutant_check_ignoring_input_overlay_is_caught(out, monkeypatch):
    """Мутант: `check` читает вход с диска, игнорируя подмену, — условие основного теста нарушается."""
    live = Src().text(FINAL)
    changed = _mutate(live, _pick(out))
    real = build.Src
    monkeypatch.setattr(build, "Src", lambda root=build.ROOT, overlay=None: real(root, None))
    probs = build.check(out_dir=out, overlay={FINAL: changed})
    assert not any("SLAJD" in p for p in probs)  # мутант слеп: основной тест на нём упал бы


def test_check_writes_nothing(out):
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    build.check(out_dir=out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
