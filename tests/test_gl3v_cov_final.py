"""Р4-COV2 п. 1, 3: итоговые материалы (STAT/FINAL*, T4/C4/C4_FULL.md), снимок sha; мутанты «DM не из FINAL», «резерв засчитан гибриду»."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.cov import build as B, cells as C, fin, known, src  # noqa: E402

C4_TEXT = """# Гибрид, цикл 4
## h = 1
**Итог.** принята цепочка **D1**; М17 full шкалы О 0.3689; цель 0.300 **не достигнута**.
## h = 5
**Итог.** **резерв = HAR-C (B0 = H, толкование (47))**: ступени не приняты; М17 full шкалы О 0.6106; цель 0.600.
## h = 22
**Итог.** **резерв = LightGBM (B0 = L, толкование (47))**: ступени не приняты; М17 full шкалы О 0.9280.
"""


C7_TEXT = """# Гибрид, цикл 7
## h = 5
**Итог.** принято на dev: ступень ANC (ворота пройдены); М17 full шкалы О 0.6166; цель 0.600 **не достигнута** (+2.77 %).
"""
C7_RESERVE = "## h = 5\n**Итог.** **резерв = HAR-C (B0 = H, толкование (47))**: ступени не приняты; М17 full шкалы О 0.6106; цель 0.600.\n"


def _write(tmp_path, text, c7=None):
    p = tmp_path / fin.C4_FILE
    p.parent.mkdir(parents=True)
    p.write_text(text, encoding="utf-8")
    if c7 is not None:  # h5 с выпуска R7 читается из C7_FULL.md (109)
        q = tmp_path / fin.C7_FILE
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_text(c7, encoding="utf-8")
    return tmp_path


def test_hybrid_c4_known_answer(tmp_path):
    root = _write(tmp_path, C4_TEXT, C7_TEXT)
    assert fin.hybrid_c4(root, 1) == (0.3689, 1, "")
    assert fin.hybrid_c4(root, 5) == (0.6166, 1, "")  # h5 — C7 ANC (принято на dev), не резерв; число из C7_FULL.md, а не из C4 (там 0,6106)
    assert fin.hybrid_c4(root, 22) == (0.928, 0, "резерв = LightGBM")
    assert fin.hybrid_c4(_write(tmp_path / "r", C4_TEXT, C7_RESERVE), 5) == (0.6106, 0, "резерв = HAR-C")  # мутант: канал h5 указывает на резерв — другое число и пометка
    with pytest.raises(SystemExit):  # h5 читается из C7_FULL.md: без этого файла (мутант «h5 из C4») — отказ, не молчаливое число цикла 4
        fin.hybrid_c4(_write(tmp_path / "n", C4_TEXT), 5)


def test_hybrid_c4_refuses_without_summary_line(tmp_path):
    with pytest.raises(SystemExit):
        fin.hybrid_c4(_write(tmp_path, "## h = 1\nтекст без итога\n"), 1)


def test_real_cells_hybrid_reserve_is_not_achievement():
    import json
    cs = C.build()
    h = {c.h: c for c in cs if c.model == "Гибрид"}
    hb = json.loads((ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json").read_text(encoding="utf-8"))["hybrid"]  # (109): канал h5 — из манифеста; число — пересчёт из ряда
    assert h[5].rec_id == "F" and not h[5].status.endswith("резерв = HAR-C") and h[5].best == pytest.approx(hb["numbers"]["m17_full"], abs=5e-5)
    assert h[22].rec_id == "резерв = LightGBM" and h[22].status.endswith("резерв = LightGBM")
    assert not h[5].achieved and not h[22].achieved  # h5: 0,6166 против цели 0,600 — не достигнута; резерв h22 — не достижение (47)
    assert h[5].best > h[5].target


def test_mutant_reserve_counted_as_hybrid_is_caught(monkeypatch):
    """Резерв ниже цели и даже «с принятой ступенью» (мутант счёта ступеней) — не достижение (47); счётчик 1 остаётся 6, известный ответ зелёный."""
    monkeypatch.setattr(C, "_hybrid", lambda root, h: (0.5, 1, "резерв = X") if h in (5, 22) else fin.hybrid_c4(root, h))
    cs = C.build()
    assert C.counters(cs)["достигнуто"][0] == 6 and not any(c.achieved for c in cs if c.model == "Гибрид")
    # тот же гибрид без пометки резерва и с принятой ступенью — достижение (контроль: тест различает случаи)
    monkeypatch.setattr(C, "_hybrid", lambda root, h: (0.5, 1, "") if h in (5, 22) else fin.hybrid_c4(root, h))
    assert C.counters(C.build())["достигнуто"][0] == 8
    monkeypatch.setattr(C, "build", lambda root=src.ROOT: cs)  # cs — мутант: h5 помечен резервом
    assert known.run() == 1  # с R7 канал h5 не резерв: известный ответ краснеет на мутанте «канал h5 указывает на резерв»
    monkeypatch.undo()
    assert known.run() == 0  # на действующем итоге — зелёный


def test_dm_comes_from_final_zh1_not_from_dm_tekushchie():
    assert fin.DM_FILE.endswith("STAT/FINAL_ZH1.csv") and fin.HYP_FILE.endswith("STAT/FINAL_ZH5.csv")
    seen = []
    orig = src.rows
    src.rows = lambda root, rel: (seen.append(rel), orig(root, rel))[1]
    try:
        B.render()
    finally:
        src.rows = orig
    assert fin.DM_FILE in seen and not any("DM_TEKUSHCHIE" in r for r in seen)


def test_mutant_dm_not_from_final_is_caught(monkeypatch):
    """Мутант: DM из прежнего DM_TEKUSHCHIE.csv — другие строки и статусы: отказ или иной счётчик 4."""
    monkeypatch.setattr(fin, "DM_FILE", f"{src.OT}/STAT/DM_TEKUSHCHIE.csv")
    try:
        got = C.counters(C.build())["основных подтверждено"]
    except (SystemExit, KeyError):
        return  # формат другой — поймано
    assert got != (1, 9)


def test_main_dm_known_answer_from_final():
    import csv
    rs = fin.dm_main(src.ROOT)
    raw = [r for r in csv.DictReader(open(ROOT / "docs/otchety/gl3v/STAT/FINAL_ZH1.csv", encoding="utf-8")) if r["family"] == "main" and r["window"] == "full"]  # независимое чтение
    assert len(rs) == len(raw) == 9
    for st in (fin.CONFIRMED, fin.PARTIAL):
        assert [r["status"] for r in rs].count(st) == [r["status"] for r in raw].count(st) >= 1, st
    res = {int(r["h"]) for r in raw if r["hybrid"].startswith("резерв")}
    assert {int(r["h"]) for r in rs if r["reserve"] == "да"} == res == {22}  # (109): резерв только h22; h5 — канал ANC (резерв HAR-C — справочная строка вне девяти)
    assert all(r["status"] == "недостаточно данных" for r in rs if r["reserve"] == "да")


def test_snapshot_detects_changed_input_and_new_file():
    snap = src.snapshot(src.ROOT)
    assert src.snap_diff(src.ROOT, snap) == []
    some = next(k for k in snap["files"] if k.endswith("FINAL_ZH1.csv"))
    snap["files"][some] = "0" * 64
    snap["files"]["docs/otchety/gl3v/STAT/FINAL_NEW.csv"] = "1" * 64
    assert src.snap_diff(src.ROOT, snap) == sorted([some, "docs/otchety/gl3v/STAT/FINAL_NEW.csv"])


def test_snapshot_covers_every_final_group():
    names = list(src.snapshot(src.ROOT)["files"])
    for part in ("TAB_ITOG_3.1.csv", "FIG_ITOG_3.1.png", "FIG_ITOG_REESTR.md", "FIG_UTVERZHDENIYA.md", "TAB3_SNAPSHOT.json", "STAT/FINAL_ZH1.csv", "STAT/FINAL.md",
                 "T4/C4/C4_FULL.md", "PROTOKOL_OTLOZH.md", "TAB/CH2/2_7_rv_stat.csv", "VERIFY_R4B.md"):
        assert any(n.endswith(part) for n in names), part


def test_deferred_check_not_done_while_protocol_is_document(tmp_path):
    p = tmp_path / fin.OTL_FILE
    p.parent.mkdir(parents=True)
    p.write_text("Статус: **документ, не исполнение.**", encoding="utf-8")
    assert fin.deferred_done(tmp_path) is False
    p.write_text("Статус: исполнено, результат в OTL/RESULT.md", encoding="utf-8")
    assert fin.deferred_done(tmp_path) is True


def test_verdicts_partial_when_something_not_checked(tmp_path):
    p = tmp_path / fin.V4B_FILE
    p.parent.mkdir(parents=True)
    p.write_text("| № | пункт | вердикт |\n|---|---|---|\n| 3 | RMSE/MAE, табл. 3.8/3.9 | **воспроизведено** 60 из 60; 3 значения — **не проверено** |\n"
                 "| 4 | `TAB_ITOG_3.5`, `T2019` | **воспроизведено** (6 ячеек) |\n", encoding="utf-8")
    v = fin.verdicts(tmp_path)
    assert v["3.8"][0] == v["3.9"][0] == "частично" and v["3.5"] == ("воспроизведено", "VERIFY_R4B п. 4")
