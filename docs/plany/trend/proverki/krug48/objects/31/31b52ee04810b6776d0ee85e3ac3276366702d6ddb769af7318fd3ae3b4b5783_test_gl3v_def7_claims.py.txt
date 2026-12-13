"""DEF7 п. 2: подпись гибрида проверяется по каждому упоминанию h5/h22, а не по строке (VERIFY_R7: слово от h5 прикрывало h22).
Р7-T8b (выпуск FIX R8): подпись — канал блока `hybrid` (`T4C8H<h>.F`, (114)), а не слово «резерв» (резерва у R8 нет); правило остаётся поупоминательным."""
import re
from pathlib import Path

from models_v2.gl3v.pres import claims

PRES = Path(claims.__file__).resolve().parents[3] / "docs/otchety/gl3v/PRES"
OK = "| QLIKE | Гибрид | 0,376 | итог; h5: T4C8H5.F: P5½; h22: T4C8H22.F: M22 |"


def _old_line_rule(ln: str) -> bool:
    """Прежнее правило: на строку одна подпись канала — истинно, если строка прошла (одна подпись «прикрывает» второе упоминание)."""
    return "t4c8h" in ln.lower()


def test_known_answer_honest_line_is_clean():
    assert claims.check_text(OK) == []


def test_label_dropped_only_at_h22_is_caught_but_old_rule_misses_it():
    bad = OK.replace("h22: T4C8H22.F: M22", "h22: M22")
    assert _old_line_rule(bad), "мутант должен проходить прежнее правило — иначе он не различает"
    got = claims.check_text(bad)
    assert got and "h22" in got[0], got


def test_label_dropped_only_at_h5_is_caught():
    bad = OK.replace("h5: T4C8H5.F: P5½", "h5: P5½")
    assert _old_line_rule(bad)
    got = claims.check_text(bad)
    assert got and "h5" in got[0], got


def test_table_row_with_bare_h22_cell_needs_channel_in_the_row():
    row = "| H1.4: гибрид против HAR-J | h22 (T4C8H22.F: M22) | 0,9137 | 0,9433 | не подтверждена |"
    assert claims.check_text(row) == []
    assert claims.check_text(row.replace(" (T4C8H22.F: M22)", "")), "строка h22 без подписи канала должна отклоняться"


def test_status_enumeration_and_source_cells_are_not_labels():
    assert claims.check_text("- Гибрид: h1 — не подтверждена; h5 (T4C8H5.F) — подтверждена по принятому критерию; h22 (T4C8H22.F) — не подтверждена.") == []
    assert claims.check_text("| Гибрид h22 (T4C8H22.F: M22) | 0,9433 | `STAT/FINAL_ZH5.csv` · H1, h22 · «QLIKE новой» |") == []  # «h22» в ячейке-источнике — не упоминание


def test_joint_mention_h5_h22_needs_both_channels():
    assert claims.check_text("- Гибрид h5/h22 — канал") != []
    assert claims.check_text("- Гибрид h5/h22 — каналы T4C8H5.F и T4C8H22.F") == []
    assert claims.check_text("- Гибрид h5/h22 — каналы T4C8H5.F")  # у h22 подписи нет
    assert re.search(r"T4C<цикл>H22\.F", " ".join(claims.check_text("- Гибрид h5/h22 — каналы T4C8H5.F")))  # сообщение называет шаблон подписи `T4C<цикл>H<h>.F` (R8: цикл 8; R9: h5, h22 — цикл 9)
    assert claims.check_text("- Гибрид h5/h22 — каналы T4C9H5.F и T4C9H22.F") == []  # R9: каналы цикла 9
    assert claims.check_text("- Гибрид h5/h22 — каналы T4C9H5.F")


def test_r9_signature_is_checked_per_mention():
    """R9 (h1 — канал цикла 8, h5 и h22 — цикла 9): подпись `T4C<цикл>H<h>.F` проверяется по каждому упоминанию, как у R8; снятая подпись у h22 ловится."""
    ok9 = "| QLIKE | Гибрид | 0,361 | итог; h5: T4C9H5.F: F5c; h22: T4C9H22.F: HS22 |"
    assert claims.check_text(ok9) == []
    got = claims.check_text(ok9.replace("h22: T4C9H22.F: HS22", "h22: HS22"))
    assert got and "h22" in got[0], got
    got = claims.check_text(ok9.replace("h5: T4C9H5.F: F5c", "h5: F5c"))
    assert got and "h5" in got[0], got


def test_real_slides_are_clean():
    for p in sorted(PRES.glob("SLAJD_*.md")):
        assert claims.check_text(p.read_text(encoding="utf-8")) == [], p.name
