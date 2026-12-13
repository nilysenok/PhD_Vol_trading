"""Р8-STAT (Ж-324 п. 8; (131)): окно 2022–2025 рядом с full на слайдах, SVOD и COV. Новые тесты; прежние не менялись.

Мутанты: «подтверждена» на слайде при p Холма окна ≥ 0,05 без оговорки; «подтверждена по принятому критерию» без окна; SVOD без пометки о техническом статусе.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from models_v2.gl3v.cov import cells as CC
from models_v2.gl3v.cov import fin
from models_v2.gl3v.cov import src as CS
from models_v2.gl3v.pres import claims
from models_v2.gl3v.pres import win as W
from models_v2.gl3v.pres.src import Src
from models_v2.gl3v.svod import sections

ROOT = Path(__file__).resolve().parents[1]
CONF = W.CONF
O_OK = {"Статус, 2022–2025": CONF, "p Холма, 2022–2025": "0,0161"}
O_BAD = {"Статус, 2022–2025": "не подтверждена", "p Холма, 2022–2025": "0,3000"}


def test_combine_known_answers():
    assert W.combine(CONF, O_OK) == f"{CONF} на full и на 2022–2025 (p Холма окна 0,0161)"
    assert W.combine(CONF, O_BAD).startswith("подтверждена на full; на 2022–2025 не подтверждена") and CONF not in W.combine(CONF, O_BAD)
    assert W.combine(CONF, None) == f"{CONF}; окно 2022–2025 не считалось"  # строка без пары в окне
    assert W.combine("не подтверждена", O_OK) == "не подтверждена"
    assert "на 2022–2025:" in W.combine("подтверждена частично", O_BAD)


def test_overall_confirmed_only_when_every_horizon_confirmed_in_window(monkeypatch):
    src = Src(ROOT)
    rows = {1: O_OK, 5: O_OK, 22: O_OK}
    monkeypatch.setattr(W, "oos_row", lambda s, hyp, h: rows[h])
    assert W.overall(src, CONF) == f"{CONF} на full и на 2022–2025 (на всех горизонтах)"
    rows[5] = O_BAD
    got = W.overall(src, CONF)
    assert CONF not in got.split("(")[0] and "не на всех горизонтах" in got and "h5 — не подтверждена" in got  # мутант «все три» не проходит


def test_mutation_confirmed_at_p_holm_ge_005_without_caveat_is_caught():
    ok = f"- h1 — {CONF} на full и на 2022–2025 (p Холма окна 0,0161)."
    assert claims.check_window(ok) == []
    mut = f"- h5 — {CONF} на full и на 2022–2025 (p Холма окна 0,2596)."  # мутант: «подтверждена» при p Холма окна ≥ 0,05
    assert any("не меньше порога" in b for b in claims.check_window(mut))
    bare = f"- h1 — {CONF}; окончательное подтверждение — отложенная проверка Ж7."  # мутант: без окна 2022–2025
    assert any("без окна 2022–2025" in b for b in claims.check_window(bare))
    honest = "- h5 — подтверждена на full; на 2022–2025 не подтверждена (p Холма окна 0,2596)."
    assert claims.check_window(honest) == []


def test_real_slides_never_claim_confirmed_without_window_and_check_text_clean():
    d = ROOT / "docs/otchety/gl3v/PRES"
    seen = 0
    for p in sorted(d.glob("SLAJD_*.md")):
        t = p.read_text(encoding="utf-8")
        assert claims.check_text(t) == [] and claims.check_window(t) == [], p.name
        body = claims.strip_original(t)
        for ln in body.splitlines():
            if CONF in ln and "на full и на 2022–2025" not in ln and "Дополнительные гипотезы" not in ln and "критерию»" not in ln:
                assert "2022–2025" in ln, (p.name, ln[:120])
                seen += 1
    s =(d / "SLAJD_4.md").read_text(encoding="utf-8")
    assert "подтверждена на full; на 2022–2025 не подтверждена" in s and "h1 — " + CONF + " на full и на 2022–2025" in s
    assert seen >= 1


def test_real_slide_window_p_values_are_cells_of_r11():
    """Каждое p Холма окна в формулировке слайда 4 есть и в ячейках-источниках, и в R11_ZNACH.csv."""
    s = (ROOT / "docs/otchety/gl3v/PRES/SLAJD_4.md").read_text(encoding="utf-8")
    ps = set(re.findall(r"p Холма окна (\d,\d+)", s))
    csv_t = (ROOT / W.R11).read_text(encoding="utf-8")
    assert ps and all(p in csv_t for p in ps)
    cells = s.split("## Предлагаемая формулировка")[0]
    assert all(p in cells for p in ps)


def test_svod_closed_text_has_no_contradiction_with_technical_status():
    out = "\n".join(sections.closed([], []))
    assert "Ни одна ячейка не закрыта" in out and "технический" in out and "не означает окончательного закрытия" in out
    svod = (ROOT / "docs/otchety/gl3v/SVOD/SVOD.md").read_text(encoding="utf-8")
    assert "горизонт завершён" in svod and "технический статус" in svod and "Ни одна ячейка не закрыта" in svod
    assert "технический" in svod.split("Ни одна ячейка не закрыта")[1][:600]  # пометка стоит в той же строке, что и «не закрыта»


def test_cov_counter_window_and_text_known_answers():
    main = fin.dm_main(ROOT)
    assert all("status_oos" in r and "p_holm_oos" in r for r in main)
    n_full = sum(r["status"] == fin.CONFIRMED for r in main)
    n_both = fin.oos_confirmed(main)
    assert 0 <= n_both <= n_full <= 9
    assert n_both == sum(r["status"] == fin.CONFIRMED and r["status_oos"].startswith(fin.CONFIRMED) for r in main)
    mut = [dict(r, status_oos="не подтверждена") for r in main]
    assert fin.oos_confirmed(mut) == 0  # окно не подтверждает — на full и на окне не подтверждено ничто
    t, c = fin.dm_text(main, "HAR-J", 5)
    assert "окно 2022–2025" in t and "p Холма окна" in t and c in (0, 1)
    assert CS.FINAL.count("STAT/R11_ZNACH.csv") == 1  # вход R11 в снимке cov
    cn = CC.counters(CC.build())
    assert cn["основных подтверждено 2022–2025"] == (n_both, 9) and cn["основных подтверждено"] == (n_full, 9)


def test_cov_without_r11_file_keeps_old_text(tmp_path):
    """Без R11_ZNACH.csv `dm_text` не добавляет окно (синтетика прежних тестов)."""
    r = {"h": "1", "base": "HAR-J: x", "status": fin.CONFIRMED, "p_holm": "0.01", "p_boot": "0.02", "reserve": "нет"}
    t, c = fin.dm_text([r], "HAR-J", 1)
    assert "2022–2025" not in t and c == 1
