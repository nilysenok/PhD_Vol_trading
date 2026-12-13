"""Р7-OTD10: статус циклов гибрида из реестра вердиктов (последняя строка главнее), ход циклов C10–C12, статус печати LSTM/GRU из STATUSY.

Мутанты: статус цикла константой; первая строка вместо последней; «ждёт проверки» вписано без проверки реестра; печать LSTM из TAB_CELLS вместо STATUSY; чужая строка реестра меняет входы закрытого цикла (№ 178 / 215).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.otd import otchet, status  # noqa: E402
from models_v2.gl3v.otd.render import Section  # noqa: E402
from models_v2.gl3v.otd.src import P, OtdError, Src  # noqa: E402

REG_HEAD = "объект,вердикт,sha256,время,примечание\n"
R1 = "h,slot,name,base,m17_base,m17_alt,adv_pct,pass\n1,S1,HG,B0,0.27,0.26,2.3,True\n1,S2,F1,B0,0.27,0.265,0.9,False\n22,S1,HD22,B0,0.5,0.49,0.87,False\n"
R1_NOH = "slot,name,base,m17_base,m17_alt,adv_pct,pass\nS1,HGN,B0,0.26,0.258,1.0,False\n"


def put(root: Path, rel: str, text: str) -> None:
    p = root / P / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def make(tmp: Path, reg: str, c12_r1: bool = False) -> Path:
    put(tmp, "VERIFY_STATUS_ITOG.csv", REG_HEAD + reg)
    put(tmp, "T4/C10/C10_R1.csv", R1)
    put(tmp, "T4/C11/A/C11A_R1.csv", R1_NOH)
    put(tmp, "T4/C11/A/C11_CARD_h1.md", "карточка")
    put(tmp, "T4/C12/C12_CARD.md", "карточка")
    if c12_r1:
        put(tmp, "T4/C12/C12_R1.csv", "h,slot,name,base,m17_base,m17_alt,adv_pct,pass\n1,S1,HGT,B0,0.27,0.26,1.19,True\n")
    return tmp


ROW_OK = "T4C10H1.F.full_h1 (HG full),воспроизведено,—,30.11 17:5x,VERIFY_C10: побитно, 1 и 2 потока; М17 0.3488\n"
ROW_REM = "T4C10H1.F.full_h1 (HG full),воспроизведено с замечаниями,—,30.11 17:5x,замечание\n"
ROW_OTHER = "C10_DEV.md / C10_R1.csv,воспроизведено,—,30.11 17:5x,x\n"


def test_last_row_wins_over_first():
    rows = lambda *c: [{"объект": o, "вердикт": v, "примечание": ""} for o, v in c]  # noqa: E731
    a = status.cycle_status(rows(("T4C10H1.F", "воспроизведено с замечаниями"), ("T4C10H1.F", "воспроизведено")), 10)[0]
    b = status.cycle_status(rows(("T4C10H1.F", "воспроизведено"), ("T4C10H1.F", "воспроизведено с замечаниями")), 10)[0]
    assert a == "воспроизведено: 1; с замечаниями: 0; иной вердикт: 0" and b == "воспроизведено: 0; с замечаниями: 1; иной вердикт: 0"


def test_no_rows_means_waiting_and_other_cycle_rows_do_not_count():
    r = [{"объект": "T4C10H1.F", "вердикт": "воспроизведено", "примечание": ""}]
    assert status.cycle_status(r, 11) == ("в реестре строк нет: ждёт проверки", 0)
    assert status.cycle_status(r, 10)[1] == 1


def test_status_follows_registry_not_a_constant(tmp_path):
    ok = status.cycles(Src(make(tmp_path / "a", ROW_OK))).rows
    rem = status.cycles(Src(make(tmp_path / "b", ROW_REM))).rows
    c10 = lambda rows: [r for r in rows if r[0] == "C10"][0][5]  # noqa: E731
    assert c10(ok) != c10(rem) and "с замечаниями: 1" in c10(rem) and "воспроизведено: 1" in c10(ok)
    for rows in (ok, rem):  # C11 и C12: строк реестра нет — «ждёт проверки» выводится, а не вписано
        assert all("ждёт проверки" in r[5] for r in rows if r[0] in ("C11", "C12"))


def test_spilled_note_commas_are_ok_but_shifted_verdict_is_refused(tmp_path):
    status.cycles(Src(make(tmp_path / "ok", ROW_OK)))  # запятые в примечании без кавычек — хвост не мешает
    with pytest.raises(OtdError, match="не распознан"):
        status.cycles(Src(make(tmp_path / "bad", "T4C10H1.unit (HG, не принят),воспроизведено,—,x,y\n")))


def test_cycles_rows_progress_and_c12_appears_when_r1_exists(tmp_path):
    rows = status.cycles(Src(make(tmp_path / "a", ROW_OK))).rows
    assert [(r[0], r[1]) for r in rows] == [("C10", "1"), ("C10", "22"), ("C11", "1"), ("C12", "—")]
    assert rows[0][2:5] == ["2", "1", "HG: 2,30"] and rows[2][2:5] == ["1", "0", "HGN: 1,00"]
    assert "считается" in rows[3][4]
    rows = status.cycles(Src(make(tmp_path / "b", ROW_OK, c12_r1=True))).rows
    assert ("C12", "1") in [(r[0], r[1]) for r in rows] and [r for r in rows if r[0] == "C12"][0][4] == "HGT: 1,19"


def used_inputs(root: Path) -> dict:
    s = Src(root)
    with s.scope() as u:
        status.cycles(s)
    return dict(u)


def test_foreign_registry_rows_do_not_change_inputs_but_cycle_rows_do(tmp_path):
    root = make(tmp_path, ROW_OK)
    before = used_inputs(root)
    p = root / P / "VERIFY_STATUS_ITOG.csv"
    p.write_text(p.read_text(encoding="utf-8") + "Таблица 9.9,воспроизведено,—,01.12,чужая запись\n", encoding="utf-8")
    assert used_inputs(root) == before  # строка чужого листа не краснит закрытую проверку
    p.write_text(p.read_text(encoding="utf-8") + ROW_OTHER, encoding="utf-8")
    assert used_inputs(root) != before


STATUSY = ("модель,h,статус,определение,основание,источник\n"
           'LSTM,1,"завершена без циклов","d","«совпало» у LSTM и GRU заменено на «не воспроизведено: исходный запуск не найден» (NN_CLOSE.md); x",s\n'
           'GJR-GARCH,1,"завершена без циклов","d","семь пунктов выполнены",s\n')


def test_print_status_from_statusy_and_override_in_section_a(tmp_path):
    put(tmp_path, "COVERAGE/STATUSY.csv", STATUSY)
    src = Src(tmp_path)
    assert status.print_status(src, "LSTM", 1) == "не воспроизведено: исходный запуск не найден"
    assert status.print_status(src, "GJR-GARCH", 1) is None
    cols = ["Модель", "Горизонт", "Диссертация", "Текущая М17", "Лучшая версия", "Простая версия", "Цель", "Статус"]
    sec = Section("a", cols, [["LSTM", "1", "0,372 (тест 2019, табл. 3.6; печать воспроизведена)", "x", "y", "—", "—", "фиксация (s)"],
                              ["GJR-GARCH", "1", "0,501 (тест 2019, табл. 3.6; печать воспроизведена)", "x", "y", "—", "—", "фиксация (s)"],
                              ["Гибрид", "1", "0,376 (full D1, табл. 3.7; печать не воспроизведена)", "x", "y", "—", "0,300", "горизонт завершён"]])
    out = otchet._sa(src, sec, 10, [11, 12]).rows
    assert out[0][2] == "0,372 (тест 2019, табл. 3.6; печать: не воспроизведено: исходный запуск не найден)"  # из STATUSY, не из TAB_CELLS
    assert out[1][2] == sec.rows[1][2]  # у GJR строка не тронута
    assert out[2][7].endswith("вне выпуска идут циклы C11, C12")


def test_no_typed_status_words_in_generator_modules():
    """Статус проверки и «ждёт проверки» в тексте генераторов константой не стоят (№ 230 а; недостаток 2 круга 2)."""
    d = ROOT / "models_v2/gl3v/otd"
    for name in ("otchet", "itog", "sloz", "znach", "hyb_a", "t1", "harj"):
        t = (d / f"{name}.py").read_text(encoding="utf-8")
        assert "воспроизведено с замечаниями" not in t, name
        assert "ждёт независимой проверки" not in t and "ждет независимой проверки" not in t, name
        assert "проверен `VERIFY_C" not in t, name
