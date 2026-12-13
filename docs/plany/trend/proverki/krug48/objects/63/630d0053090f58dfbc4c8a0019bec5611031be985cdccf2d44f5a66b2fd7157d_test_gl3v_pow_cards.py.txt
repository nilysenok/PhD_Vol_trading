"""Р7-POW: таблица ожидаемых эффектов ступеней сверена с карточками; подмена цитаты ловится; итоги по h сходятся со строками."""
import shutil

import pytest

from models_v2.gl3v.pow import cards


def test_every_numeric_entry_found_in_card_text():
    rows = cards.rows()
    num = [r for r in rows if r["exp_mid"] is not None]
    assert len(num) == len(cards.NUM)
    for r in num:
        assert r["source"].startswith("T4/") and r["source"].rsplit(":", 1)[1].isdigit()
        assert r["exp_lo"] <= r["exp_mid"] <= r["exp_hi"] and r["mde_card"] > 0
        assert r["below_hi"] <= r["below_mid"]                                   # верхняя граница ниже MDE ⇒ середина ниже


def test_none_entries_have_no_numbers():
    rows = cards.rows()
    none = [r for r in rows if r["exp_mid"] is None]
    assert none and all(r["exp_lo"] is None and r["below_mid"] is None for r in none)
    assert {r["cycle"] for r in none} <= {1, 2, 3, 4, 5}                          # числа ожидания есть только с цикла 5


def test_mutation_quote_changed_in_card_is_caught(tmp_path, monkeypatch):
    """Мутант: в карточке другое число ожидания, чем в таблице данных — отказ, а не молчаливое расхождение."""
    dst = tmp_path / "T4"
    (dst / "C5").mkdir(parents=True)
    src = cards.T4 / "C5/C5_CARD_h1.md"
    shutil.copy(src, dst / "C5/C5_CARD_h1.md")
    p = dst / "C5/C5_CARD_h1.md"
    p.write_text(p.read_text(encoding="utf-8").replace("+0,2…+0,8 %", "+0,9…+1,5 %"), encoding="utf-8")
    monkeypatch.setattr(cards, "T4", dst)
    with pytest.raises(SystemExit):
        cards._find("C5/C5_CARD_h1.md", "- M1 —", "+0,2…+0,8 %")


def test_known_counts_by_horizon():
    """Известный ответ по таблице данных: число числовых ступеней по горизонтам (18 / 14 / 16) и что ни одна ступень h5 не имеет ожидания выше MDE карточки."""
    rows = cards.rows()
    n = {h: sum(1 for r in rows if r["h"] == h and r["exp_mid"] is not None) for h in (1, 5, 22)}
    assert n == {1: 18, 5: 14, 22: 16}
    assert all(r["below_mid"] for r in rows if r["h"] == 5 and r["exp_mid"] is not None)
    assert sum(1 for r in rows if r["h"] == 22 and r["exp_mid"] is not None and not r["below_mid"]) == 2     # P22 (C8) и HS22 (C9)


def test_sha_of_cards_covers_every_source_file():
    s = cards.sha_cards()
    for r in cards.rows():
        assert r["source"].rsplit(":", 1)[0] in s
