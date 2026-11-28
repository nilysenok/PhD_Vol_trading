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


def _write(tmp_path, text):
    p = tmp_path / fin.C4_FILE
    p.parent.mkdir(parents=True)
    p.write_text(text, encoding="utf-8")
    return tmp_path


def test_hybrid_c4_known_answer(tmp_path):
    root = _write(tmp_path, C4_TEXT)
    assert fin.hybrid_c4(root, 1) == (0.3689, 1, "")
    assert fin.hybrid_c4(root, 5) == (0.6106, 0, "резерв = HAR-C")
    assert fin.hybrid_c4(root, 22) == (0.928, 0, "резерв = LightGBM")


def test_hybrid_c4_refuses_without_summary_line(tmp_path):
    with pytest.raises(SystemExit):
        fin.hybrid_c4(_write(tmp_path, "## h = 1\nтекст без итога\n"), 1)


def test_real_cells_hybrid_reserve_is_not_achievement():
    cs = C.build()
    h = {c.h: c for c in cs if c.model == "Гибрид"}
    assert h[5].rec_id == "резерв = HAR-C" and h[22].rec_id == "резерв = LightGBM"
    assert not h[5].achieved and not h[22].achieved and h[5].status.endswith("резерв = HAR-C")


def test_mutant_reserve_counted_as_hybrid_is_caught(monkeypatch):
    """Резерв ниже цели и даже «с принятой ступенью» (мутант счёта ступеней) — не достижение (47); счётчик 1 остаётся 6, известный ответ зелёный."""
    monkeypatch.setattr(C, "_hybrid", lambda root, h: (0.5, 1, "резерв = X") if h in (5, 22) else fin.hybrid_c4(root, h))
    cs = C.build()
    assert C.counters(cs)["достигнуто"][0] == 6 and not any(c.achieved for c in cs if c.model == "Гибрид")
    # тот же гибрид без пометки резерва и с принятой ступенью — достижение (контроль: тест различает случаи)
    monkeypatch.setattr(C, "_hybrid", lambda root, h: (0.5, 1, "") if h in (5, 22) else fin.hybrid_c4(root, h))
    assert C.counters(C.build())["достигнуто"][0] == 8
    monkeypatch.setattr(C, "build", lambda root=src.ROOT: cs)
    assert known.run() == 0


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
    rs = fin.dm_main(src.ROOT)
    assert [r["status"] for r in rs].count(fin.CONFIRMED) == 1 and [r["status"] for r in rs].count(fin.PARTIAL) == 1
    assert {int(r["h"]) for r in rs if r["reserve"] == "да"} == {5, 22}  # резерв — «недостаточно данных»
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
