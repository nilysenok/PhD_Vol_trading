"""Р4-COV3: матрица читает VERIFY_STATUS_ITOG.csv со снимком sha; «готов» = файл на диске = sha последней строки «воспроизведено» (п. 18 блока)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.cov import build as B, cells as C, itog, matrix as M, src  # noqa: E402

HEAD = "объект,вердикт,sha256,время,примечание\n"


def mk(tmp_path, body: bytes, rows: list):
    """Корень с итоговым файлом f.csv и файлом проверки; rows — (объект, вердикт, sha | 'ok' | 'bad')."""
    (tmp_path / src.OT).mkdir(parents=True)
    (tmp_path / "f.csv").write_bytes(body)
    good = hashlib.sha256(body).hexdigest()
    lines = [f"{o},{v},{good if s == 'ok' else '0' * 64 if s == 'bad' else s},28.11 10:00,прим" for o, v, s in rows]
    (tmp_path / itog.FILE).write_text(HEAD + "\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


def code(root, obj="Т"):
    return itog.state(root, obj, "f.csv")[0]


def test_ok_when_sha_equals_last_verdict(tmp_path):
    assert code(mk(tmp_path, b"1", [("Т", "воспроизведено", "ok")])) == "ok"


def test_file_changed_after_check_waits_and_mutant_is_caught(tmp_path, monkeypatch):
    root = mk(tmp_path, b"1", [("Т", "воспроизведено", "bad")])
    assert code(root) == "ждёт" and "ждёт повторной проверки" in itog.state(root, "Т", "f.csv")[1]
    monkeypatch.setattr(itog, "sha_match", lambda *a: True)  # мутант «файл изменён после проверки засчитан»
    assert code(root) == "ok"  # мутант даёт «готов» — честный код этого не делает (проверка выше)


def test_discrepancy_verdict_not_counted_and_mutant_is_caught(tmp_path, monkeypatch):
    root = mk(tmp_path, b"1", [("Т", "расхождение", "ok")])
    assert code(root) == "расхождение"
    monkeypatch.setattr(itog, "verdict_ok", lambda row: True)  # мутант «вердикт „расхождение“ засчитан»
    assert code(root) == "ok"


def test_last_row_wins_and_first_row_mutant_is_caught(tmp_path, monkeypatch):
    up = mk(tmp_path / "a", b"1", [("Т", "расхождение", "bad"), ("Т", "воспроизведено", "ok")])
    down = mk(tmp_path / "b", b"1", [("Т", "воспроизведено", "ok"), ("Т", "расхождение", "ok")])
    assert code(up) == "ok" and code(down) == "расхождение"

    def first_rows(root):  # мутант «первая строка объекта вместо последней»
        out: dict = {}
        for r in src.rows(root, itog.FILE):
            out.setdefault(r["объект"], r)
        return out
    monkeypatch.setattr(itog, "last_rows", first_rows)
    assert code(up) == "расхождение" and code(down) == "ok"


def test_no_row_and_no_file(tmp_path):
    root = mk(tmp_path, b"1", [("Другое", "воспроизведено", "ok")])
    assert itog.state(root, "Т", "f.csv") == ("нет проверки", "нет независимой проверки")
    assert itog.state(root, "Т", "нет")[0] == "нет файла" and itog.state(root, "Т", "missing.csv")[0] == "нет файла"


@pytest.fixture(scope="module")
def real_rows():
    return M.build(src.ROOT, C.build())


def test_real_counts_6_7_8(real_rows):
    c = M.counts(real_rows)
    assert c["таблицы"] == (9, 9) and c["рисунки"] == (9, 9) and c["слайды"] == (0, 10)  # слайдов в VERIFY_STATUS_ITOG нет


def test_real_ready_rows_carry_sha_and_time_from_last_verdict(real_rows):
    rows = {r[M.HEAD[1]]: r for r in real_rows}
    last = itog.last_rows(src.ROOT)
    for key, obj in (("Таблица 3.7", "Таблица 3.6"), ("Рисунок 3.5", "Рисунок 3.5")):  # docx 3.7 → объект блока «Таблица 3.6»; рисунок 3.5 исправлен в 14:42
        assert last[obj]["sha256"][:12] in rows[key][M.HEAD[6]] and last[obj]["время"] in rows[key][M.HEAD[6]]
    assert "14:42" in rows["Таблица 3.8"][M.HEAD[6]] and "13:59" not in rows["Таблица 3.8"][M.HEAD[6]]  # docx 3.8 → блок 3.7: последняя строка 14:42, не первая 13:59 «расхождение»


def test_mutants_change_real_counts(monkeypatch):
    honest = M.counts(M.build(src.ROOT, C.build()))
    real = itog.last_rows(src.ROOT)
    stale = {k: ({**v, "sha256": "0" * 64} if k == "Таблица 3.1" else v) for k, v in real.items()}
    monkeypatch.setattr(itog, "last_rows", lambda root: stale)
    assert M.counts(M.build(src.ROOT, C.build()))["таблицы"] == (honest["таблицы"][0] - 1, 9)  # изменённый файл — не готов
    monkeypatch.setattr(itog, "sha_match", lambda *a: True)  # мутант «изменён после проверки засчитан»
    assert M.counts(M.build(src.ROOT, C.build()))["таблицы"] == honest["таблицы"]  # возвращает «готов» — тест выше его ловит
    first: dict = {}
    for r in src.rows(src.ROOT, itog.FILE):
        first.setdefault(r["объект"], r)
    monkeypatch.undo()
    monkeypatch.setattr(itog, "last_rows", lambda root: first)  # мутант «первая строка вместо последней»
    got = M.counts(M.build(src.ROOT, C.build()))
    assert got["таблицы"][0] < honest["таблицы"][0] and got["рисунки"][0] < honest["рисунки"][0]


def test_itog_file_is_in_snapshot_and_change_is_refused():
    snap = src.snapshot(src.ROOT)
    rel = f"{src.OT}/VERIFY_STATUS_ITOG.csv"
    assert rel in snap["files"] and src.snap_diff(src.ROOT, snap) == []
    snap["files"][rel] = "0" * 64  # проверяющий дописал строку после --write
    assert src.snap_diff(src.ROOT, snap) == [rel]


def test_definition_with_block_references_is_printed_in_all_reports():
    d = itog.DEFINITION
    assert "п. 18" in d and "п. 26" in d and "последней строки" in d and "«материалы готовы» ≠ «исследование завершено»" in d
    out = B.render()
    assert all(d in out[n] for n in ("TSELI_12.md", "DISSERTATION_COVERAGE.md", "STATUSY.md"))
