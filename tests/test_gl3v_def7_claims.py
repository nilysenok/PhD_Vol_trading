"""DEF7 п. 2: подпись «резерв» проверяется по каждому упоминанию h5/h22, а не по строке (VERIFY_R7: слово от h5 прикрывало h22)."""
import re
from pathlib import Path

from models_v2.gl3v.pres import claims

PRES = Path(claims.__file__).resolve().parents[3] / "docs/otchety/gl3v/PRES"
OK = "| QLIKE | Гибрид | 0,376 | итог; h5: C7 ANC, принят на dev (резерв HAR-C — справочно); h22: резерв = LightGBM |"


def _old_line_rule(ln: str) -> bool:
    """Прежнее правило: на строку одно слово «резерв» — истинно, если строка прошла."""
    low = ln.lower()
    only5 = not re.search(r"\bh\s?22\b|H = 22", ln)
    return "резерв" in low or (only5 and "c7 anc" in low)


def test_known_answer_honest_line_is_clean():
    assert claims.check_text(OK) == []


def test_reserve_dropped_only_at_h22_is_caught_but_old_rule_misses_it():
    bad = OK.replace("h22: резерв = LightGBM", "h22: LightGBM")
    assert _old_line_rule(bad), "мутант должен проходить прежнее правило — иначе он не различает"
    got = claims.check_text(bad)
    assert got and "h22" in got[0], got


def test_label_dropped_only_at_h5_is_caught():
    bad = OK.replace("h5: C7 ANC, принят на dev (резерв HAR-C — справочно)", "h5: принят на dev")
    assert _old_line_rule(bad)
    got = claims.check_text(bad)
    assert got and "h5" in got[0], got


def test_table_row_with_bare_h22_cell_needs_reserve_in_the_row():
    row = "| H1.4: гибрид против HAR-J | h22 | 0,9137 | 0,9280 | недостаточно данных (гибрид не построен, резерв = LightGBM) |"
    assert claims.check_text(row) == []
    assert claims.check_text(row.replace(", резерв = LightGBM", "")), "строка h22 без слова «резерв» должна отклоняться"


def test_status_enumeration_and_source_cells_are_not_labels():
    assert claims.check_text("- Гибрид: h1 — не подтверждена; h5 — не подтверждена; h22 — недостаточно данных (резерв = LightGBM).") == []
    assert claims.check_text("| Гибрид h22 (резерв = LightGBM) | 0,9280 | `STAT/FINAL_ZH5.csv` · H1, h22 · «QLIKE новой» |") == []


def test_joint_mention_h5_h22_needs_reserve():
    assert claims.check_text("- Гибрид h5/h22 — C7 ANC") != []
    assert claims.check_text("- Гибрид h5/h22 — C7 ANC и резерв") == []


def test_real_slides_are_clean():
    for p in sorted(PRES.glob("SLAJD_*.md")):
        assert claims.check_text(p.read_text(encoding="utf-8")) == [], p.name
