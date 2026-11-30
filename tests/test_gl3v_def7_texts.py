"""DEF7 п. 3 и 5: подпись слайда 3 (гибрид h5 = C7 ANC, резерв HAR-C справочно) и единая фраза «C7 ANC на тесте 2019 не считался» во всех местах строки гибрида h5."""
import csv
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GL = ROOT / "docs/otchety/gl3v"


def _read(rel: str) -> str:
    return (GL / rel).read_text(encoding="utf-8")


def test_slide3_label_of_h5_cell_is_hybrid_channel_of_manifest_block():
    """R8: подпись ячейки h5 на слайде 3 — «Гибрид h5 (<канал блока манифеста>)», число — QLIKE новой из FINAL_ZH5; слова «резерв» у числа нет (канал вместо резерва)."""
    block = json.loads(_read("FIX/FIX_h5.json"))["hybrid"]
    s = _read("PRES/SLAJD_3.md")
    assert "QLIKE резерва" not in s and "резерв = " not in s
    z5 = next(r for r in csv.DictReader(_read("STAT/FINAL_ZH5.csv").splitlines()) if r["Горизонт"] == "h5" and r["window"] == "full" and r["Гипотеза"].startswith("H1 (официальная"))
    row = next(ln for ln in s.splitlines() if ln.startswith("| QLIKE гибрида: Гибрид h5 ("))
    assert f"({block['id']}: {block['stage']})" in row and f"| {float(z5['QLIKE новой']):.4f}".replace(".", ",") in row
    assert f"{float(block['numbers']['m17_full']):.4f}".replace(".", ",") in row  # число слайда = число блока манифеста


@pytest.mark.xfail(strict=True, reason="ждёт Р7-W8: T2019/TAB_ITOG_3.5 не пересобраны под R8, в строке h5 ещё «C7 ANC» (RED_R8.md № 3); снять метку после пересборки")
def test_t2019_h5_hybrid_row_says_channel_not_computed_everywhere():
    """R8 (ждёт Р7-W8, пока `tab3`/`t2019` не пересобраны): гибрид h5 — канал блока манифеста (P5½); на тесте 2019 он не считался — единая фраза во всех местах строки; прежнего «C7 ANC» и «резерв = HAR-C, расчёта нет» нет."""
    st = json.loads(_read("FIX/FIX_h5.json"))["hybrid"]["stage"]
    row = next(r for r in csv.DictReader(_read("TAB/T2019/T2019.csv").splitlines()) if r["model"] == "Гибрид" and r["h"] == "5")
    assert st in row["note"] and "не считался" in row["note"] and "C7 ANC на тесте 2019" not in row["note"]
    t35 = _read("TAB/TAB_ITOG_3.5.md")
    h5 = [ln for ln in t35.splitlines() if ln.startswith("| Гибрид | H = 5 |") or ln.startswith("| первое место | H = 5 |")]
    assert len(h5) == 2 and all(st in ln and "не считался" in ln and "резерв = HAR-C, расчёта нет" not in ln for ln in h5), h5
    assert f"{st} на тесте 2019 не считался" in _read("TAB/T2019/T2019.md")


def test_t2019_other_horizons_keep_plain_reserve_text():
    t35 = _read("TAB/TAB_ITOG_3.5.md")
    h22 = [ln for ln in t35.splitlines() if ln.startswith("| Гибрид | H = 22 |")]
    assert h22 and "C7 ANC" not in h22[0] and re.search(r"резерв = LightGBM", h22[0])
