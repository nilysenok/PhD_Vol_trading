"""DEF7 п. 3 и 5: подпись слайда 3 (гибрид h5 = C7 ANC, резерв HAR-C справочно) и единая фраза «C7 ANC на тесте 2019 не считался» во всех местах строки гибрида h5."""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GL = ROOT / "docs/otchety/gl3v"


def _read(rel: str) -> str:
    return (GL / rel).read_text(encoding="utf-8")


def test_slide3_label_of_h5_cell_is_hybrid_not_reserve_and_reserve_number_is_separate_cell():
    s = _read("PRES/SLAJD_3.md")
    assert "QLIKE резерва: Гибрид h5" not in s  # «резерва» рядом с числом C7 ANC читалось как число резерва
    assert "| QLIKE гибрида: Гибрид h5 (C7 ANC" in s and "| 0,6166 |" in s
    z7 = next(r for r in csv.DictReader(_read("STAT/FINAL_ZH7.csv").splitlines()) if r["h"] == "5" and r["window"] == "full")
    assert f"| QLIKE резерва HAR-C h5 — справочно, не гибрид | {float(z7['m17_base']):.4f}".replace(".", ",") in s
    assert "резерв HAR-C (QLIKE 0,6106) — справочно, не достижение гибрида" in s


def test_t2019_h5_hybrid_row_says_c7_anc_not_computed_everywhere():
    row = next(r for r in csv.DictReader(_read("TAB/T2019/T2019.csv").splitlines()) if r["model"] == "Гибрид" and r["h"] == "5")
    assert "C7 ANC" in row["note"] and "не считался" in row["note"] and "справочно" in row["note"]
    t35 = _read("TAB/TAB_ITOG_3.5.md")
    h5 = [ln for ln in t35.splitlines() if ln.startswith("| Гибрид | H = 5 |") or ln.startswith("| первое место | H = 5 |")]
    assert len(h5) == 2 and all("C7 ANC" in ln and "не считался" in ln for ln in h5), h5
    assert "на тесте 2019 он не считался" in t35 and "C7 ANC на тесте 2019 не считался" in _read("TAB/T2019/T2019.md")


def test_t2019_other_horizons_keep_plain_reserve_text():
    t35 = _read("TAB/TAB_ITOG_3.5.md")
    h22 = [ln for ln in t35.splitlines() if ln.startswith("| Гибрид | H = 22 |")]
    assert h22 and "C7 ANC" not in h22[0] and re.search(r"резерв = LightGBM", h22[0])
