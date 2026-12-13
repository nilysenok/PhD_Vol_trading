"""Р4-COV3: слайды — по статусу PRES/SLAJD_*.md и проверке; строки проверки слайда нет — «нет независимой проверки», не «готов»."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.cov import itog, matrix as M, src  # noqa: E402

H = M.HEAD


def mk(tmp_path, status: str, rows: list, body_extra: str = ""):
    """Слайд 24 с заданным статусом; rows — (вердикт, 'ok' | 'bad') строки проверки объекта «Слайд 24» (по порядку)."""
    (tmp_path / src.OT / "PRES").mkdir(parents=True, exist_ok=True)
    body = f"# Слайд 24\n\nСтатус: **{status}**\n{body_extra}"
    p = tmp_path / src.OT / "PRES" / "SLAJD_24.md"
    p.write_text(body, encoding="utf-8")
    good = hashlib.sha256(p.read_bytes()).hexdigest()
    lines = [f"Слайд 24,{v},{good if s == 'ok' else '1' * 64},28.11 15:00,прим" for v, s in rows]
    (tmp_path / itog.FILE).write_text("объект,вердикт,sha256,время,примечание\n" + "\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


def row(root):
    return M._slide_row(root, "24", "x", ["SOSTAV"], {"SOSTAV": True})


def test_no_check_row_is_not_ready(tmp_path):
    r = row(mk(tmp_path, "подтверждается", []))
    assert r[H[6]] == "нет независимой проверки" and not r[H[8]].startswith("материал готов") and "нет независимой проверки" in r[H[8]]


def test_each_status_with_verified_file_is_ready(tmp_path):
    for i, st in enumerate(("подтверждается", "изменено", "снято")):
        r = row(mk(tmp_path / str(i), st, [("воспроизведено", "ok")]))
        assert r[H[8]].startswith("материал готов") and r[H[6]].startswith("да: воспроизведено")


def test_changed_discrepancy_and_first_row_are_not_ready(tmp_path, monkeypatch):
    assert row(mk(tmp_path / "a", "изменено", [("воспроизведено", "bad")]))[H[6]].startswith("ждёт повторной проверки")
    assert not row(mk(tmp_path / "a", "изменено", [("воспроизведено", "bad")]))[H[8]].startswith("материал готов")
    assert row(mk(tmp_path / "b", "изменено", [("расхождение", "ok")]))[H[6]].startswith("нет: вердикт «расхождение»")
    up = mk(tmp_path / "c", "изменено", [("расхождение", "ok"), ("воспроизведено", "ok")])
    assert row(up)[H[8]].startswith("материал готов")  # побеждает последняя строка
    monkeypatch.setattr(itog, "last_rows", lambda root: {r["объект"]: r for r in reversed(src.rows(root, itog.FILE))})  # мутант «первая строка»
    assert not row(up)[H[8]].startswith("материал готов")


def test_deps_and_waiting_cells_still_block_a_verified_slide(tmp_path):
    ok = mk(tmp_path / "a", "изменено", [("воспроизведено", "ok")])
    assert M._slide_row(ok, "24", "x", ["3.7"], {"3.7": False})[H[8]].startswith("материал собран, ждёт: 3.7")
    w = mk(tmp_path / "b", "изменено", [("воспроизведено", "ok")], "| ждёт |\n")
    assert row(w)[H[8]].startswith("материал собран, ждёт: ячейки слайда")


def test_real_slides_have_no_independent_check_and_none_is_ready():
    cells = M.build(src.ROOT, __import__("models_v2.gl3v.cov.cells", fromlist=["build"]).build(src.ROOT))
    sl = [r for r in cells if r[H[1]].startswith("Слайд")]
    assert len(sl) == 10 and all(r[H[6]] == "нет независимой проверки" for r in sl)
    assert not any(r[H[8]].startswith("материал готов") for r in sl)
