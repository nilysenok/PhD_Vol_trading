"""Р4-COV2 п. 2: статусы 7 моделей × 3 h по определениям п. 18–20; мутанты «статус без определения», «резерв засчитан гибриду»."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.cov import build as B, cells as C, fin, status as S  # noqa: E402


@pytest.fixture(scope="module")
def rs():
    return S.rows(C.build(), ROOT)


def by(rs, m, h):
    return next(r for r in rs if r["модель"] == m and r["h"] == str(h))


def test_21_rows_seven_models_three_horizons(rs):
    assert [(r["модель"], r["h"]) for r in rs] == [(m, str(h)) for h in (1, 5, 22) for m in S.MODELS7]


def test_every_status_has_definition_with_block_reference(rs):
    assert S.undefined(rs) == []
    for r in rs:
        assert r["определение"] and "п. " in r["определение"] or "(47)" in r["определение"], r["статус"]
    assert all("п. " in ref for _, ref in S.DEFS.values())


def test_known_statuses(rs):
    assert by(rs, "HAR-J", 22)["статус"] == "горизонт завершён, цель не достигнута"  # (56): циклы исчерпаны, 0,914 против 0,900
    assert by(rs, "LightGBM", 1)["статус"] == "горизонт завершён, цель не достигнута"
    assert by(rs, "XGBoost", 22)["статус"] == "горизонт завершён, цель достигнута"
    assert by(rs, "HAR-J", 1)["статус"] == "горизонт завершён, цель достигнута"
    assert by(rs, "Гибрид", 1)["статус"] == "горизонт завершён, цель не достигнута"
    assert by(rs, "Гибрид", 22)["статус"] == "резерв"  # (47), (67): резерв — только h22; h5 с выпуска R7 — канал C7 ANC (109)
    vr7 = ROOT / "docs/otchety/gl3v/VERIFY_R7.md"  # (106): пока отчёта повторной проверки итога h5 нет (или он не называет T4C7H5 «воспроизведено») — «проводится проверка»
    txt = vr7.read_text(encoding="utf-8") if vr7.exists() else ""
    verified = "T4C7H5" in txt and "воспроизведено" in txt and "не воспроизведено" not in txt
    assert by(rs, "Гибрид", 5)["статус"] == ("горизонт завершён, цель не достигнута" if verified else "проводится проверка")
    assert by(rs, "Гибрид", 5)["статус"] != "резерв"  # мутант «канал h5 указывает на резерв»
    assert {by(rs, m, h)["статус"] for m in ("GJR-GARCH", "LSTM", "GRU") for h in (1, 5, 22)} == {"завершена без циклов, заморожена"}  # (69): проверка завершена; «проводится проверка» отменено
    assert [(r["модель"], r["h"]) for r in rs if r["статус"] == "проводится проверка"] == ([] if verified else [("Гибрид", "5")])  # только объект, ждущий повторной проверки R7
    assert not any(r["статус"].startswith("горизонт окончательно принят") for r in rs)  # отложенная проверка — документ, не исполнение


def test_mutant_status_without_definition_is_caught(monkeypatch, rs):
    monkeypatch.delitem(S.DEFS, "резерв")
    assert S.undefined(rs) == ["резерв"]
    with pytest.raises(SystemExit):
        B.render()


def test_mutant_empty_definition_is_caught(rs):
    bad = [dict(r, определение="") if r["модель"] == "HAR-J" and r["h"] == "1" else r for r in rs]
    assert S.undefined(bad) == ["горизонт завершён, цель достигнута"]


def test_mutant_reserve_counted_as_finished_is_caught(monkeypatch):
    """Мутант: резерв гибрида h5/h22 засчитан завершённой моделью — счётчик 3 растёт с 10 до 12."""
    cs = C.build()
    ok = C.counters(cs)["оформлено"][0]
    monkeypatch.setattr(S, "_hybrid", lambda c, root: ("горизонт завершён, цель не достигнута", "мутант"))
    assert C.counters(cs)["оформлено"][0] == ok + 2 and ok == 10


def test_accepted_requires_deferred_check(monkeypatch):
    """Принят окончательно — только при исполненной отложенной проверке: пока протокол — документ, не принят ни один."""
    cs = C.build()
    assert C.counters(cs)["принято"] == (0, 12)
    monkeypatch.setattr(fin, "deferred_done", lambda root: True)
    rows = S.rows(cs, ROOT)
    assert by(rows, "HAR-J", 1)["статус"] == "горизонт окончательно принят"
    assert by(rows, "HAR-J", 22)["статус"] == "горизонт завершён, цель не достигнута"  # цель не достигнута — принят быть не может


def test_exhausted_cycles_come_from_interpretation_56(tmp_path):
    (tmp_path / "docs/resheniya").mkdir(parents=True)
    (tmp_path / S.TOLK).write_text("**(56) Исчерпанные циклы.** нет нужных строк\n**(57)** x", encoding="utf-8")
    with pytest.raises(SystemExit):
        S.exhausted(tmp_path)
    assert S.exhausted(ROOT) == {("HAR-J", 22), ("LightGBM", 1), ("LightGBM", 22)}


def test_status_csv_written_and_equal_to_render():
    r = B.render()
    assert "STATUSY.csv" in r and r["STATUSY.csv"].count("\n") == 22  # шапка + 21 строка
    assert "Определения статусов" in r["STATUSY.md"] and "п. 18" in r["STATUSY.md"]
