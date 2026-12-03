"""Р5-PRESFIX: подписи слайдов 7, 24, 25 — оговорка о ключах, подпись строки «Гибрид h1», название эмитента вместо типа акции; мутанты ловятся."""
from __future__ import annotations

import re

import gl3v_fixt8_lib as L8
import pytest

from models_v2.gl3v.pres import build, s_oth, s_res, sostav
from models_v2.gl3v.pres.src import SOSTAV, BuildError, Src
from models_v2.gl3v.tab3.spec import HJS

SEVEN = ("AFLT", "HYDR", "RTKM", "MTLR", "OGKB", "PHOR", "LSRG")
ISSUERS = {"AFLT": "Аэрофлот", "HYDR": "РусГидро", "RTKM": "Ростелеком", "MTLR": "Мечел", "OGKB": "ОГК-2", "PHOR": "ФосАгро", "LSRG": "ЛСР"}
CAVEAT = "общих ключах семи рядов"


def _s25(text: str) -> list:
    return [ln for ln in text.splitlines() if ln.startswith("| QLIKE |")]


def _all():
    return build.render_all(Src())


def _labels(rows: list) -> list:
    return [r.split("|")[2].strip() for r in rows]


def test_slide25_every_qlike_row_carries_keys_caveat():
    """(142): строки QLIKE слайда 25 — точная HAR-J, простая (имя из spec.HJS; на h1, h5), гибрид; оговорка об общих ключах — в каждой."""
    text = _all()["SLAJD_25.md"]
    rows = _s25(text)
    assert _labels(rows) == ["HAR-J (точная)", HJS, "Гибрид"]
    for r in rows:
        assert CAVEAT in r and "n = 39236" in r and "слайдов 3, 5, 13, 14, 16" in r
    simple = [c.strip() for c in rows[1].split("|")]
    assert simple[4] != "—" and simple[6] != "—" and simple[7] == simple[8] == "—"  # итог h1, h5 есть; h22 — прочерки
    others = [ln for ln in text.splitlines() if ln.startswith(("| RMSE", "| MAE"))]
    assert others and not any(CAVEAT in ln for ln in others)
    assert sum(HJS in ln for ln in others) == 2  # простая есть и у RMSE, и у MAE


def test_slide25_mutant_simple_row_lost_is_caught(monkeypatch):
    """Простая потеряна на слайде 25 (прочерки на h1 и h5): сборка отказывает правилом (142) `need_simple` с причиной «число на h1 и h5» (L8: отказ раньше проверки теста)."""
    monkeypatch.setattr(s_oth, "SIMPLE_H", ())
    with pytest.raises(BuildError, match=r"слайд 25: \(142\): строка «HAR-J \(простая\)» — число на h1 и h5, прочерк на h22"):
        test_slide25_every_qlike_row_carries_keys_caveat()


def test_slide25_mutant_simple_row_lost_is_caught_by_own_check_without_build_rule(monkeypatch):
    """Прежний уровень: правило сборки снято — собственная проверка теста (итог h1, h5 не прочерк) всё равно ловит потерянную простую."""
    monkeypatch.setattr(s_oth, "SIMPLE_H", ())
    monkeypatch.setattr(build, "need_simple", lambda num, text: [])
    with pytest.raises(AssertionError):
        test_slide25_every_qlike_row_carries_keys_caveat()


def test_slide25_mutant_caveat_lost_in_simple_row_is_caught(monkeypatch):
    real = s_oth._metric_rows

    def mut(src, n):
        rows, f, t = real(src, n)
        for r in rows:
            if r[1] == HJS and r[0] == "QLIKE":
                r[-1] = r[-1].replace(s_oth.keys_note(n) + "; ", "")
        return rows, f, t

    monkeypatch.setattr(s_oth, "_metric_rows", mut)
    with pytest.raises(AssertionError):
        test_slide25_every_qlike_row_carries_keys_caveat()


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
