"""К10-Л3: блоки отчёта круга — «попытки нарастающим итогом» (всегда) и «умолчания, принятые без владельца» (текст `krug_N/UMOLCHANIYA.md`, если файл есть; нет файла — блока нет, отчёт прежний).
Известный ответ: на синтетике круга 8 нарастающий итог — 18 попыток (две прежние + 8 ступеней × 2 формы); текст умолчаний входит в отчёт дословно; таблица шире 60 знаков в файле умолчаний —
отказ ДО записи (POPYTKI.csv и PROSMOTRY.csv не меняются). Мутант: блок не читается из файла — пойман."""
from __future__ import annotations

import pytest
import test_gl3v_xgbtik_st30_helpers as H

from models_v2.gl3v.xgbtik import st30_reestr as RE, st30_report as O, st30_run as RUN

DA = "да, 07.12.2026, тест"
TEXT = "- У8: целевая функция q — `reg:gamma` (в таблице 2.6 её нет).\n- Умолчание 2: порог 100 пар.\n"


def world(tmp_path, monkeypatch, umolch=None):
    ctx, pkg = H.write_world(tmp_path, None, H.make_package())
    monkeypatch.setattr(RE, "PACKAGES", {pkg.name: pkg})
    if umolch is not None:
        (ctx.krug_dir(8) / "UMOLCHANIYA.md").write_text(umolch, encoding="utf-8")
    return ctx


def test_no_file_no_block_and_attempts_block_present(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch)
    assert RUN.otkryt(ctx, 8, DA, log=lambda *_: None) == 0
    text = (ctx.krug_dir(8) / "OTCHET_KRUG_8.md").read_text(encoding="utf-8")
    assert "Умолчания, принятые без владельца" not in text and "Попыток нарастающим итогом: 18;" in text


def test_file_text_enters_report_verbatim(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch, TEXT)
    assert RUN.otkryt(ctx, 8, DA, log=lambda *_: None) == 0
    text = (ctx.krug_dir(8) / "OTCHET_KRUG_8.md").read_text(encoding="utf-8")
    assert "## (ж) Умолчания, принятые без владельца\n\n" + TEXT.strip() in text
    assert RUN.check(ctx, 8, log=lambda *_: None) == 0  # сверка видит тот же блок


def test_wide_table_in_umolchaniya_refuses_before_any_write(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch, "| " + "x" * 70 + " |\n")
    before = H.snapshot(ctx)
    with pytest.raises(ValueError, match="шире 60"):
        RUN.otkryt(ctx, 8, DA, log=lambda *_: None)
    assert H.snapshot(ctx) == before


def test_mutant_block_not_read_from_file_is_caught(tmp_path, monkeypatch):
    ctx = world(tmp_path, monkeypatch, TEXT)
    monkeypatch.setattr(O, "umolch_of", lambda path: None)
    assert RUN.otkryt(ctx, 8, DA, log=lambda *_: None) == 0
    assert TEXT.strip() not in (ctx.krug_dir(8) / "OTCHET_KRUG_8.md").read_text(encoding="utf-8")  # тест первого случая видит именно это
