"""Р4-COV2 п. 1: матрица читает итоговые файлы (TAB_ITOG, FIG_ITOG, CH2, PRES) вместо «нет: будет после итогового прогона full»."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.cov import cells as C, matrix as M, src  # noqa: E402

H = M.HEAD


@pytest.fixture(scope="module")
def rows():
    return {r[H[1]]: r for r in M.build(src.ROOT, C.build())}


def test_no_stale_will_be_after_final_run(rows):
    assert not any("будет после итогового прогона" in c for r in rows.values() for c in r.values())


def test_docx_numbers_map_to_block_file_names(rows):
    for docx, blk in M.BLOCK_NO.items():
        assert rows[f"Таблица {docx}"][H[7]].endswith(f"TAB_ITOG_{blk}.csv"), docx
    assert rows["Таблица 3.9"][H[7]].endswith("TAB_ITOG_3.8.csv")  # RMSE/MAE


def test_chapter_two_from_ch2_files_and_statuses(rows):
    assert rows["Таблица 2.7"][H[7]].endswith("2_7_rv_stat.csv") and rows["Таблица 2.7"][H[8]] == "готова"
    assert rows["Таблица 2.10"][H[4]].startswith("частично") and "после цикла 4" in rows["Таблица 2.10"][H[4]]
    assert rows["Таблица 2.5"][H[7]].count("2_5_") == 2  # два файла


def test_waiting_cells_are_shown_not_hidden(rows, tmp_path):
    """Ячейки «ждёт» / «нет ряда» не прячутся. Ожидание — из самих файлов TAB_ITOG_* (после Р4-T2019H и Р4-TAB3c их нет, не вписано руками)."""
    for docx, blk in M.BLOCK_NO.items():
        text = (src.ROOT / src.OT / "TAB" / f"TAB_ITOG_{blk}.csv").read_text(encoding="utf-8")
        n = sum(text.count(w) for w in M.WAIT)
        cell = rows[f"Таблица {docx}"][H[4]]
        if n:
            assert cell.startswith("частично: ячеек «ждёт»") and str(n) in cell, docx
        else:
            assert cell.startswith("да (") and "пустых ячеек нет" in cell, docx
    # известный ответ на синтетике: файл с двумя пометками — «частично … 2», а не «да» (мутант «ждёт не считается» падает здесь)
    (tmp_path / "TAB_ITOG_x.csv").write_text("a,b\nждёт,1\nнет ряда,2\n3,4\n", encoding="utf-8")
    assert M._newnum(tmp_path, "3.5", str(tmp_path / "TAB_ITOG_x.csv"), {}) == "частично: ячеек «ждёт» / «нет ряда»: 2"
    (tmp_path / "TAB_ITOG_y.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    assert M._newnum(tmp_path, "3.5", str(tmp_path / "TAB_ITOG_y.csv"), {}).startswith("да (")


def _verified(obj: str, rel: str) -> bool:
    """Из реестра: последняя строка объекта «воспроизведено» и sha файла на диске равен sha строки (независимо от кода cov)."""
    import csv
    import hashlib
    last = {}
    with (src.ROOT / src.OT / "VERIFY_STATUS_ITOG.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            last[r["объект"]] = r
    r = last.get(obj)
    p = src.ROOT / rel
    return bool(r) and r["вердикт"].strip() == "воспроизведено" and p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"].strip()


def test_independent_check_from_verify_status_itog(rows):
    """Глава 3: независимая проверка — по VERIFY_STATUS_ITOG (последняя строка + sha файла); 3.9 → блок 3.8 реестра."""
    for key in M.TABLES[10:]:
        r = rows[f"Таблица {key}"]
        ok = _verified(f"Таблица {M.BLOCK_NO[key]}", r[H[7]])
        assert r[H[6]].startswith("да: воспроизведено (VERIFY_STATUS_ITOG") == ok, key
        assert (r[H[8]] == "готова") == (ok and r[H[4]].startswith("да")), key  # готовность не обходит проверку
    assert rows["Таблица 3.9"][H[6]].startswith("да: воспроизведено (VERIFY_STATUS_ITOG")
    assert rows["Таблица 3.6"][H[6]].startswith("да: воспроизведено (VERIFY_STATUS_ITOG")
    assert rows["Таблица 2.7"][H[6]] != rows["Таблица 3.9"][H[6]]  # глава 2 по-прежнему по VERIFY_R4B


def test_figures_ready_by_verify_status_itog(rows):
    for k in M.FIGS:
        r = rows[f"Рисунок {k}"]
        assert r[H[7]].endswith(f"FIG_ITOG_{k}.csv")
        ok = _verified(f"Рисунок {k}", r[H[7]])
        assert (r[H[8]] == "готова") == ok, k
        assert ok == r[H[6]].startswith("да: воспроизведено (VERIFY_STATUS_ITOG"), k
    figs = [rows[f"Рисунок {k}"] for k in M.FIGS]
    assert M.counts(list(rows.values()))["рисунки"] == (sum(r[H[8]] == "готова" for r in figs), 9) == (9, 9)
    assert M.counts(list(rows.values()))["таблицы"] == (9, 9)


def test_slides_wait_when_pres_directory_is_absent(tmp_path):
    for sl, (what, deps) in M.SLIDES.items():
        r = M._slide_row(tmp_path, sl, what, deps, {d: True for d in deps})
        assert "ждёт Р4-PRES" in r[H[7]] and r[H[8]] == "нет: ждёт Р4-PRES"


def test_real_slides_read_pres_files_without_independent_check(rows):
    """Каталог PRES/ есть, но в VERIFY_STATUS_ITOG нет строк «Слайд …»: ни один слайд не готов (в т. ч. 24); «ждёт» таблиц не прячется."""
    import csv
    with (src.ROOT / src.OT / "VERIFY_STATUS_ITOG.csv").open(encoding="utf-8", newline="") as f:
        assert not any(r["объект"].startswith("Слайд") for r in csv.DictReader(f))
    s = {r[H[1]].split(":")[0]: r for r in rows.values() if r[H[1]].startswith("Слайд")}
    assert len(s) == 10 and all(r[H[7]].endswith(".md") for r in s.values())
    assert M.counts(list(rows.values()))["слайды"] == (0, 10)
    assert s["Слайд 24"][H[8]] == "материал собран, нет независимой проверки"
    assert all(r[H[8]].startswith("материал собран") and "нет независимой проверки" in r[H[8]] for r in s.values())
    ready = {k: rows[f"Таблица {k}"][H[8]] == "готова" for k in M.TABLES}
    ready.update({f"рис. {k}": rows[f"Рисунок {k}"][H[8]] == "готова" for k in M.FIGS})
    assert not ready["2.1"]  # слайд 6 ждёт таблицу 2.1 — это видно в статусе
    for k, r in s.items():  # зависимость от неготовых таблиц, если такая есть, остаётся видна
        deps = M.SLIDES[k.split()[1]][1]
        missing = [d for d in deps if d in ready and not ready[d]]
        assert (", ".join(missing) in r[H[8]]) if missing else ("ждёт:" not in r[H[8]]), k


def _write_registry(root, rows_):
    (root / src.OT).mkdir(parents=True, exist_ok=True)
    body = "объект,вердикт,sha256,время,примечание\n" + "".join(f"{o},{v},{s},28.11 15:00,x\n" for o, v, s in rows_)
    (root / src.OT / "VERIFY_STATUS_ITOG.csv").write_text(body, encoding="utf-8")


def test_slide_ready_only_with_status_and_verified_registry_row(tmp_path):
    import hashlib
    d = tmp_path / src.OT / "PRES"
    d.mkdir(parents=True)
    p = d / "SLAJD_24.md"
    p.write_text("Статус: подтверждается\n", encoding="utf-8")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    _write_registry(tmp_path, [])  # синтетический реестр без строки слайда
    r = M._slide_row(tmp_path, "24", "x", ["SOSTAV"], {"SOSTAV": True})
    assert r[H[8]] == "материал собран, нет независимой проверки" and r[H[7]].endswith("SLAJD_24.md")
    _write_registry(tmp_path, [("Слайд 24", "воспроизведено", sha)])
    r = M._slide_row(tmp_path, "24", "x", ["SOSTAV"], {"SOSTAV": True})
    assert r[H[8]].startswith("материал готов") and r[H[6]].startswith("да: воспроизведено")
    assert M._slide_row(tmp_path, "24", "x", ["SOSTAV"], {"SOSTAV": False})[H[8]].startswith("материал собран, ждёт")  # зависимость не спрятана
    _write_registry(tmp_path, [("Слайд 24", "воспроизведено", "0" * 64)])  # файл изменён после проверки
    r = M._slide_row(tmp_path, "24", "x", ["SOSTAV"], {"SOSTAV": True})
    assert not r[H[8]].startswith("материал готов") and "ждёт повторной проверки" in r[H[8]]
    _write_registry(tmp_path, [("Слайд 24", "расхождение", sha)])
    assert not M._slide_row(tmp_path, "24", "x", ["SOSTAV"], {"SOSTAV": True})[H[8]].startswith("материал готов")
    assert M._slide_row(tmp_path, "25", "x", [], {})[H[8]] == "нет: ждёт Р4-PRES"
