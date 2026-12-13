"""Р4-COV3: матрица читает VERIFY_STATUS_ITOG.csv со снимком sha; «готов» = файл на диске = sha последней строки «воспроизведено» (п. 18 блока)."""
from __future__ import annotations

import csv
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


def _own_last_ok(obj: str) -> bool:
    """Последняя строка объекта в реестре — «воспроизведено» (свой разбор csv; sha не сверяется)."""
    mine = _own_rows(src.ROOT / src.OT / "VERIFY_STATUS_ITOG.csv", obj)
    return bool(mine) and mine[-1]["вердикт"].strip() == "воспроизведено"


def _own_ready(obj: str, rel: str) -> bool:
    """Объект готов: последняя строка «воспроизведено» и sha файла на диске = sha строки (R7: изменённые файлы ждут повторной проверки (106))."""
    import hashlib
    mine = _own_rows(src.ROOT / src.OT / "VERIFY_STATUS_ITOG.csv", obj)
    p = src.ROOT / rel
    return _own_last_ok(obj) and p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == mine[-1]["sha256"].strip()


def test_real_counts_6_7_8(real_rows):
    """Ожидание — из реестра и sha файлов на диске своим кодом; не (9, 9): после выпуска R7 изменённые файлы ждут повторной независимой проверки (106)."""
    c = M.counts(real_rows)
    rows = {r[M.HEAD[1]]: r for r in real_rows}
    tabs = sum(_own_ready(f"Таблица {M.BLOCK_NO[k]}", rows[f"Таблица {k}"][M.HEAD[7]]) for k in M.TABLES[10:])
    figs = sum(_own_ready(f"Рисунок {k}", rows[f"Рисунок {k}"][M.HEAD[7]]) for k in M.FIGS)
    assert c["таблицы"] == (tabs, 9) and c["рисунки"] == (figs, 9) and c["слайды"] == (0, 10)  # слайдов в VERIFY_STATUS_ITOG нет


def test_real_ready_rows_carry_sha_and_time_from_last_verdict(real_rows):
    rows = {r[M.HEAD[1]]: r for r in real_rows}
    last = itog.last_rows(src.ROOT)
    for key, obj in (("Таблица 3.7", "Таблица 3.6"), ("Рисунок 3.5", "Рисунок 3.5")):  # docx 3.7 → объект блока «Таблица 3.6»; рисунок 3.5 исправлен в 14:42
        assert last[obj]["sha256"][:12] in rows[key][M.HEAD[6]] and last[obj]["время"] in rows[key][M.HEAD[6]]
    # docx 3.8 → блок 3.7; ожидание читается из входа своим разбором csv (не кодом cov): последняя «воспроизведено», не первая
    mine = _own_rows(src.ROOT / src.OT / "VERIFY_STATUS_ITOG.csv", "Таблица 3.7")
    good = [r for r in mine if r["вердикт"].strip() == "воспроизведено"]
    cell = rows["Таблица 3.8"][M.HEAD[6]]
    assert len(mine) > 1 and good[-1]["время"] in cell and good[-1]["sha256"][:12] in cell
    assert mine[0]["время"] == good[-1]["время"] or mine[0]["время"] not in cell  # время первого вердикта не подставлено


def _own_rows(path, obj):
    with open(path, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["объект"].strip() == obj]


def test_own_parser_last_not_first_on_synthetic_and_first_mutant_caught(tmp_path):
    p = tmp_path / "r.csv"
    p.write_text(HEAD + "О,расхождение," + "1" * 64 + ",28.11 13:59,a\nО,воспроизведено," + "2" * 64 + ",29.11 00:52,b\n", encoding="utf-8")
    rs = _own_rows(p, "О")
    last = [r for r in rs if r["вердикт"] == "воспроизведено"][-1]
    assert last["время"] == "29.11 00:52" and last["sha256"] == "2" * 64
    assert rs[0]["время"] != last["время"]  # мутант «первая строка объекта» даёт 28.11 13:59 — отличается


def test_mutants_change_real_counts(monkeypatch):
    honest = M.counts(M.build(src.ROOT, C.build()))
    real = itog.last_rows(src.ROOT)
    rows0 = {r[M.HEAD[1]]: r for r in M.build(src.ROOT, C.build())}
    tmpl = next(iter(real.values()))
    fresh = {}  # после выпуска файлы таблиц изменены и ждут повторной проверки (106): честно готовое состояние строим копией реестра, sha строки = sha файла на диске
    for k in M.TABLES[10:]:
        rel = rows0[f"Таблица {k}"][M.HEAD[7]]
        if rel != "нет" and (src.ROOT / rel.split("; ")[0]).is_file():
            fresh[f"Таблица {M.BLOCK_NO[k]}"] = {**real.get(f"Таблица {M.BLOCK_NO[k]}", tmpl), "объект": f"Таблица {M.BLOCK_NO[k]}", "вердикт": "воспроизведено", "sha256": itog.sha_full(src.ROOT, rel.split("; ")[0])}
    assert fresh  # хотя бы один файл таблицы есть на диске
    real = {**real, **fresh}
    monkeypatch.setattr(itog, "last_rows", lambda root: real)
    honest = M.counts(M.build(src.ROOT, C.build()))
    assert honest["таблицы"][0] >= len(fresh)  # честно готовые таблицы нужны для мутации
    victim = sorted(fresh)[0]
    stale = {k: ({**v, "sha256": "0" * 64} if k == victim else v) for k, v in real.items()}  # копия реестра: sha строки ≠ файлу
    monkeypatch.setattr(itog, "last_rows", lambda root: stale)
    assert M.counts(M.build(src.ROOT, C.build()))["таблицы"] == (honest["таблицы"][0] - 1, 9)  # изменённый файл — не готов
    monkeypatch.setattr(itog, "sha_match", lambda *a: True)  # мутант «изменён после проверки засчитан»
    allowed = M.counts(M.build(src.ROOT, C.build()))["таблицы"]
    assert allowed[0] > honest["таблицы"][0] - 1  # мутант вернул изменённый файл в «готов»: число выше счёта при изменённом файле (honest - 1); не равно honest — другие таблицы могли устареть после проверки (регенерация потребителей, R8)
    first: dict = {}
    for r in src.rows(src.ROOT, itog.FILE):
        first.setdefault(r["объект"], r)
    monkeypatch.undo()
    multi = {o for o in first if len(_own_rows(src.ROOT / src.OT / "VERIFY_STATUS_ITOG.csv", o)) > 1}
    assert multi  # есть объект с несколькими строками: первая и последняя различаются
    first_mut = {**real, **{o: first[o] for o in multi}}  # мутант «первая строка вместо последней»: объекты с историей берут первую строку, остальные — как в честной копии
    monkeypatch.setattr(itog, "last_rows", lambda root: first_mut)
    got = M.counts(M.build(src.ROOT, C.build()))
    assert got != honest and got["таблицы"][0] <= honest["таблицы"][0] and got["рисунки"][0] <= honest["рисунки"][0]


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
