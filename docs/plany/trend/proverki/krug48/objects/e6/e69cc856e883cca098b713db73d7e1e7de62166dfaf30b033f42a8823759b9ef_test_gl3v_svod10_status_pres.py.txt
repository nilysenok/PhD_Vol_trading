"""Р7-SVOD10: единый источник статусов (COVERAGE), расхождение очереди со статусом цели, журнал агентов (разбор), «сильнейшая» версия и база значимости."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import svod10_helpers  # noqa: E402,F401  (путь к корню репозитория)

from models_v2.gl3v.cov import cells as cov_cells_mod  # noqa: E402
from models_v2.gl3v.cov import cur, src  # noqa: E402
from models_v2.gl3v.cov import status as cov_status  # noqa: E402
from models_v2.gl3v.svod import cur as one_cell  # noqa: E402
from models_v2.gl3v.svod import sections  # noqa: E402


@pytest.fixture(scope="module")
def cells():
    return cov_cells_mod.build(src.ROOT)


def _v(model, sid, role, dev, full, rec=False, kl="KL1"):
    return {"model": model, "series_id": sid, "role": role, "kl": kl, "recommended": rec, "m17_full_cal": full, "numbers": {"m17_dev": dev}}


# ---------- единый источник статусов ----------

def test_status_has_one_source_and_follows_rule_reached_iff_recommended_le_goal(cells):
    rs = {(r["модель"], int(r["h"])): r["статус"] for r in cov_status.rows(cells, src.ROOT)}
    for c in cells:
        got = rs[(c.model, c.h)]
        reached = c.rec <= c.target if c.model != "Гибрид" else c.achieved
        assert c.achieved == reached or c.model == "Гибрид"
        assert ("цель достигнута" in got) == c.achieved and ("цель не достигнута" in got) == (not c.achieved) or got.startswith("проводится"), (c.model, c.h, got)


def test_svod_table_status_column_is_the_coverage_status(cells):
    rows = {(r[0], int(r[1])): r for r in one_cell.rows(cells, src.ROOT)}
    rs = {(r["модель"], int(r["h"])): r["статус"] for r in cov_status.rows(cells, src.ROOT)}
    simple = {k: v for k, v in rows.items() if k[0] == "HAR-J (простая)"}
    main = {k: v for k, v in rows.items() if k[0] != "HAR-J (простая)"}
    assert sorted(simple) == [("HAR-J (простая)", 1), ("HAR-J (простая)", 5)] and len(main) == 12 and len(rows) == 14
    # (142): статус цели HAR-J — в строке рекомендованной («простая»), основная строка (точная) отсылает к ней; прочие — статус покрытия
    for (m, h), v in main.items():
        if (m, h) in {("HAR-J", 1), ("HAR-J", 5)}:
            assert v[7] == "—" and "статус цели — в строке «HAR-J (простая)»" in v[8], (m, h, v[7], v[8])
            assert simple[("HAR-J (простая)", h)][8] == rs[(m, h)]
        else:
            assert v[8] == rs[(m, h)], (m, h)
    for c in cells:
        row = simple.get(("HAR-J (простая)", c.h)) if c.model == "HAR-J" and ("HAR-J (простая)", c.h) in simple else rows[(c.model, c.h)]
        assert row[7] == ("да" if c.achieved else "нет")
        assert (row[7] == "нет") == ("цель не достигнута" in row[8])  # одной ячейкой «завершён» и «не достигнута» не противоречат правилу


def test_contradiction_detector_flags_not_reached_for_reached_cell_and_only_that(cells):
    och = {"HAR-J": {"следующий этап": "h1, h5, h22 зафиксированы (манифесты FIX_h1/FIX_h5/FIX_h22.json); h22 — цель 0,900 не достигнута: цикл 5"},
           "LightGBM": {"следующий этап": "h1 и h22 — цели не достигнуты (следующая гипотеза)"}}
    bad = one_cell.contradictions(och, cells)
    assert [(m, h) for m, h, _ in bad] == [("HAR-J", 22)]  # LightGBM h1, h22 цели действительно не достигнуты; h1, h5 HAR-J названы вне фразы «не достигнута»


def test_contradiction_mutant_all_horizons_in_part_would_flag_wrong_cells(cells):
    """Мутант детектора «все горизонты части» ложно называл бы h1 и h5 HAR-J; честный — нет."""
    och = {"HAR-J": {"следующий этап": "h1, h5 зафиксированы; h22 — цель не достигнута"}}
    assert [h for _, h, _ in one_cell.contradictions(och, cells)] == [22]


# ---------- журнал агентов ----------

def _csv(tmp_path, body: str) -> Path:
    p = tmp_path / "AGENTY.csv"
    p.write_text("волна,лист,роль,модель_агента,задача,итог,время_мин\n" + body, encoding="utf-8")
    return p


def test_agenty_last_wave_rows_and_unquoted_comma_in_result(tmp_path):
    p = _csv(tmp_path, "7e,A,кодер,sonnet,старое,итог,5\n7f,B,кодер,sonnet,задача,вырос на +1,19 % dev,31\n7f,C,тестировщик,haiku,тест,ок,7\n")
    out, probs, last = sections.agenty(p)
    text = "\n".join(out)
    assert probs == [] and last == "7f" and "| B | кодер | sonnet | задача | вырос на +1,19 % dev | 31 |" in text and "| A |" not in text


def test_agenty_snapshot_sha_changes_with_row_and_time_must_be_number(tmp_path):
    a = sections.agenty(_csv(tmp_path, "7f,B,кодер,sonnet,задача,итог,31\n"))[0]
    b = sections.agenty(_csv(tmp_path, "7f,B,кодер,sonnet,задача,другой итог,31\n"))[0]
    assert sections.snapshot_of("\n".join(a)) != sections.snapshot_of("\n".join(b))
    _, probs, _ = sections.agenty(_csv(tmp_path, "7f,B,кодер,sonnet,задача,итог,много\n"))
    assert probs and "не число" in probs[0]


def test_agenty_missing_file_or_wave_is_refusal(tmp_path):
    assert sections.agenty(tmp_path / "нет.csv")[1]
    assert sections.agenty(_csv(tmp_path, "7f,B,кодер,sonnet,задача,итог,3\n"), wave="9z")[1]


# ---------- сильнейшая версия и значимость ----------

def test_strongest_by_dev_known_answer_and_exact_not_strongest_is_flagged():
    vs = [_v("M", "ex", "exact", 0.40, 0.60), _v("M", "st", "extra:прежняя рекомендованная", 0.38, 0.62), _v("M", "rec", "simple", 0.41, 0.63, rec=True),
          _v("M", "ref", "extra:справочно: исходная", 0.30, 0.90)]  # справочная строка в «сильнейшие» не входит
    o = cur.pick(vs, "M", 5, 9)
    assert (o.best.sid, o.cur.sid, o.strongest.sid) == ("ex", "rec", "st") and not o.best_is_strongest
    assert "не сильнейшая" in cur.strongest_note(o) and "st" in cur.strongest_note(o)
    vs[1]["numbers"]["m17_dev"] = 0.45
    assert cur.pick(vs, "M", 5, 9).best_is_strongest


def test_pick_refuses_zero_or_two_exact_or_recommended():
    for bad in ([_v("M", "a", "simple", 1, 1, rec=True)], [_v("M", "a", "exact", 1, 1), _v("M", "b", "exact", 1, 1), _v("M", "c", "simple", 1, 1, rec=True)]):
        with pytest.raises(SystemExit):
            cur.pick(bad, "M", 1, 9)


def test_against_names_base_version_and_mismatch():
    o = cur.pick([_v("M", "ex", "exact", 0.40, 0.60), _v("M", "st", "extra:прежняя рекомендованная", 0.38, 0.62), _v("M", "rec", "simple", 0.41, 0.63, rec=True)], "M", 5, 9)
    row = lambda i: [{"h": "5", "base": "M: x", "base_id": i, "base_kl": "KL1"}]
    assert "точная, но не сильнейшая" in cur.against(row("ex"), o)
    assert "не точная" in cur.against(row("rec"), o)
    with pytest.raises(SystemExit):
        cur.against([], o)


