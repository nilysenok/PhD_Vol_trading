"""Р5-PRESFIX: подписи слайдов 7, 24, 25 — оговорка о ключах, подпись строки «Гибрид h1», название эмитента вместо типа акции; мутанты ловятся."""
from __future__ import annotations

import re

import gl3v_fixt8_lib as L8
import pytest

from models_v2.gl3v.pres import build, s_oth, s_res, sostav
from models_v2.gl3v.pres.src import SOSTAV, BuildError, Src

SEVEN = ("AFLT", "HYDR", "RTKM", "MTLR", "OGKB", "PHOR", "LSRG")
ISSUERS = {"AFLT": "Аэрофлот", "HYDR": "РусГидро", "RTKM": "Ростелеком", "MTLR": "Мечел", "OGKB": "ОГК-2", "PHOR": "ФосАгро", "LSRG": "ЛСР"}
CAVEAT = "общих ключах семи рядов"


def _s25(text: str) -> list:
    return [ln for ln in text.splitlines() if ln.startswith("| QLIKE |")]


def _all():
    return build.render_all(Src())


def test_slide25_both_qlike_rows_carry_keys_caveat():
    rows = _s25(_all()["SLAJD_25.md"])
    assert len(rows) == 2
    for r in rows:
        assert CAVEAT in r and "n = 39236" in r and "слайдов 3, 5, 13, 14, 16" in r
    others = [ln for ln in _all()["SLAJD_25.md"].splitlines() if ln.startswith(("| RMSE", "| MAE"))]
    assert others and not any(CAVEAT in ln for ln in others)


def test_slide25_mutant_caveat_removed_is_caught(monkeypatch):
    monkeypatch.setattr(s_oth, "keys_note", lambda n: "")
    rows = _s25(build.render_all(Src())["SLAJD_25.md"])
    assert not all(CAVEAT in r for r in rows)


def test_slide7_hybrid_h1_row_no_bare_fix_h1_claim():
    t = _all()["SLAJD_7.md"]
    row = next(ln for ln in t.splitlines() if ln.startswith("| Гибрид h1 ("))  # подпись строки — с каналом блока манифеста (R8–R9 `T4C8H1.F`, R10 `T4C10H1.F`)
    chan = L8.hybrid(1)["id"]
    assert "| 39236 |" in row and chan in row
    assert "n = 39236 общих ключей семи рядов" in t and "наборы разные" in t  # оговорка о ключах — примечание таблицы (слайд 7), не в строке
    assert not re.search(r"(?<!ряд с )(?<!но «итог» — )на ключах FIX_h1", row)


def test_expl_known_answer_and_untouched_rows():
    assert s_res.expl({"объяснение": "D1 (цикл 2) на ключах FIX_h1", "n": "39236"}) == (
        "D1 (цикл 2); ряд с ключами FIX_h1, но «итог» — на общих ключах семи рядов (n = 39236)")
    assert s_res.expl({"объяснение": "цель достигнута (-22,0 %; цель 0,48)", "n": "39236"}) == "цель достигнута (-22,0 %; цель 0,48)"


def test_slide24_shows_issuer_not_share_type():
    t = _all()["SLAJD_24.md"].split("## Новые числа")[1]
    for tk, nm in ISSUERS.items():
        row = next(ln for ln in t.splitlines() if f"| {tk} |" in ln)
        assert nm in row and "не из docx 2.1" in row
        assert not re.search(r"(\sао|-ао|\sап)\s*\|", row)
    assert "SOSTAV_17.md" in t and "подтвердить" in t


def test_issuers_parsed_for_all_seven():
    assert {k: v for k, v in sostav.issuers(Src()).items() if k in SEVEN} == ISSUERS


def test_mutant_issuer_note_missing_refuses():
    live = Src().text(SOSTAV)
    bad = live.replace("Ростелеком (подтвердить)", "(подтвердить)", 1)
    assert bad != live
    iss = sostav.issuers(Src(overlay={SOSTAV: bad}))
    with pytest.raises(BuildError, match="нет названия эмитента"):
        s_oth.comp_label("RTKM", {"RTKM": (s_oth.NOT_IN_SRC, "x")}, {k: v for k, v in iss.items() if k != "RTKM"})


def test_comp_label_known_answer_docx_name_kept():
    assert s_oth.comp_label("SBER", {"SBER": ("Сбербанк", "Финансы")}, {}) == "Сбербанк"
    assert s_oth.comp_label("LSRG", {"LSRG": (s_oth.NOT_IN_SRC, "x")}, {"LSRG": "ЛСР"}) == "ЛСР (не из docx 2.1, подтвердить)"
