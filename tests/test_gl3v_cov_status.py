"""Р4-COV2 п. 2: статусы 7 моделей × 3 h по определениям п. 18–20; мутанты «статус без определения», «резерв засчитан гибриду»."""
from __future__ import annotations

import sys
from pathlib import Path

import gl3v_fixt8_lib as L8
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.cov import build as B, cells as C, fin, status as S  # noqa: E402


@pytest.fixture(scope="module")
def rs():
    return S.rows(C.build(), ROOT)


def hybrid_pending_hs() -> set:
    """Горизонты с блоком `hybrid`, чей итог ещё не проверен независимо (106): в реестре вердиктов `VERIFY_STATUS_ITOG.csv` нет подтверждающих строк ряда full и dev-единицы канала (R8: `T4C8H<h>.F.full_h<h>`,
    `T4C8H<h>.unit_h<h>_O`; последняя строка каждого — «воспроизведено» / «с замечаниями»). Канал — из манифеста, статус — своё чтение реестра (R8 статус берёт из реестра, не из `VERIFY_R<выпуск>.md`)."""
    return {h for h in (1, 5, 22) if L8.hybrid(h) and not L8.hybrid_verified_by_registry(h)}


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
    done = {True: "горизонт завершён, цель достигнута", False: "горизонт завершён, цель не достигнута"}
    for m, h in (("HAR-J", 22), ("LightGBM", 1), ("XGBoost", 22), ("HAR-J", 1)):  # (56): циклы исчерпаны; статус — по цели рекомендованной версии (независимое чтение манифеста и TSELI.csv)
        assert by(rs, m, h)["статус"] == done[L8.reached(m, h)], (m, h)
    assert not L8.reached("LightGBM", 1) and L8.reached("XGBoost", 22) and L8.reached("HAR-J", 1)  # известные ответы, не зависят от выпуска
    assert L8.reached("HAR-J", 22) == (L8.release(22) >= 9)  # R8: 0,914 против 0,900 — не достигнута; R9 (125) Б1: точная T1c10.J1b 0,892 — достигнута
    pending = hybrid_pending_hs()  # горизонты с блоком канала в манифесте, итог которых ждёт повторной проверки (106)
    for h in (1, 5, 22):
        st = by(rs, "Гибрид", h)["статус"]
        if h in pending:
            assert st == "проводится проверка", (h, st)
        elif L8.hybrid(h):
            assert st == "горизонт завершён, цель не достигнута", (h, st)
        elif h == 1:
            assert L8.release(h) < 8 and st == "горизонт завершён, цель не достигнута"  # R7: канал h1 — D1 цикла 4, VERIFY_R4 (блока в манифесте нет)
        else:
            assert L8.release(h) < 8 and st == "резерв"  # (47), (67): резерв — только h22 выпуска R7; с R8 канал есть на каждом h
        assert (st != "резерв") == bool(L8.hybrid(h) or h == 1), (h, st)  # мутант «канал указывает на резерв»
    assert {by(rs, m, h)["статус"] for m in ("GJR-GARCH", "LSTM", "GRU") for h in (1, 5, 22)} == {"завершена без циклов, заморожена"}  # (69): проверка завершена; «проводится проверка» отменено
    assert [(r["модель"], int(r["h"])) for r in rs if r["статус"] == "проводится проверка"] == [("Гибрид", h) for h in sorted(pending)]  # только объекты, ждущие повторной проверки выпуска
    assert not any(r["статус"].startswith("горизонт окончательно принят") for r in rs)  # отложенная проверка — документ, не исполнение


def test_mutant_status_without_definition_is_caught(monkeypatch, rs):
    used = "горизонт завершён, цель не достигнута"  # статус, который в таблице есть (HAR-J h22 по (56)); R8: «резерв» в таблице нет — определение удалять нечему
    assert any(r["статус"] == used for r in rs) and used in S.DEFS
    monkeypatch.delitem(S.DEFS, used)
    assert S.undefined(rs) == [used]
    with pytest.raises(SystemExit):
        B.render()


def test_mutant_empty_definition_is_caught(rs):
    bad = [dict(r, определение="") if r["модель"] == "HAR-J" and r["h"] == "1" else r for r in rs]
    assert S.undefined(bad) == ["горизонт завершён, цель достигнута"]


def test_mutant_reserve_counted_as_finished_is_caught(monkeypatch):
    """Мутант: гибрид без независимой проверки (или резерв) засчитан завершённой моделью — счётчик 3 растёт ровно на число таких строк (число — из таблицы статусов, не константа)."""
    cs = C.build()
    ok = C.counters(cs)["оформлено"][0]
    unfinished = sum(1 for r in S.rows(cs, ROOT) if r["модель"] == "Гибрид" and not r["статус"].startswith("горизонт завершён"))
    monkeypatch.setattr(S, "_hybrid", lambda c, root: ("горизонт завершён, цель не достигнута", "мутант"))
    assert C.counters(cs)["оформлено"][0] == ok + unfinished


def test_accepted_requires_deferred_check(monkeypatch):
    """Принят окончательно — только при исполненной отложенной проверке: пока протокол — документ, не принят ни один."""
    cs = C.build()
    assert C.counters(cs)["принято"] == (0, 12)
    monkeypatch.setattr(fin, "deferred_done", lambda root: True)
    rows = S.rows(cs, ROOT)
    assert by(rows, "HAR-J", 1)["статус"] == "горизонт окончательно принят"
    assert not L8.reached("LightGBM", 1) and by(rows, "LightGBM", 1)["статус"] == "горизонт завершён, цель не достигнута"  # цель не достигнута — принят быть не может
    assert by(rows, "HAR-J", 22)["статус"] == ("горизонт окончательно принят" if L8.reached("HAR-J", 22) else "горизонт завершён, цель не достигнута")  # R9: цель достигнута — принимается при исполненной проверке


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
