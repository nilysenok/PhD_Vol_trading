"""К10-Л3: отчёт круга 9 — строки «рядом»: справка «опора без деревьев» каждой из опор k, g, m (форма выбора; у G0 — `exp`) и опора + 0,25 поправки той же группы; у круга 8 таблица прежняя
(`wide=False`: справка только своей группы). Известный ответ — синтетика с узнаваемыми числами; мутант: справка только группы выбора — пойман."""
from __future__ import annotations

from test_gl3v_xgbtik_st30_pravilo import row

from models_v2.gl3v.xgbtik import st30_report as O

GOALS = {("harj_2019_otdelno", h): 0.3 for h in (1, 5, 22)}
HARJ = {h: {"full_a": 0.5, "t19": 0.31, "dev": 0.29} for h in (1, 5, 22)}


def rows(h: int = 5) -> list:
    out = [row(h, "T12_26gqv100", "G0", "g·q", "v100", 0.40, 0.61, 0.30), row(h, "T12_26gq12", "G0", "g·q", "12", 0.45, 0.71, 0.31, rol="ryadom"),
           row(h, "T26gqu25", "G0", "g·q", "u25", 0.41, 0.62, 0.32, rol="ryadom")]
    for i, o in enumerate("kgm"):  # у справки формы — прежние одиннадцать; здесь две: exp и T2a (G0 у неё нет)
        out += [row(h, f"T26{o}_0", "exp", o, "0", 0.50 + i / 100, 0.80 + i / 100, 0.50 + i / 100, rol="spravka"), row(h, f"T26{o}_0", "T2a", o, "0", 0.9, 0.9, 0.9, rol="spravka")]
    return out


def near(wide: bool) -> list:
    r = rows()
    return O.near_rows(r, {5: {"row": r[0], "status": "допущена", "gruppa": "g·q"}}, HARJ, GOALS, {s["stupen"]: (5, 22) for s in r}, wide=wide)


def test_wide_rows_show_every_opora_without_trees_and_opora_plus_025():
    t = near(True)
    labels = [x[1] for x in t]
    assert labels == ["выбор", "деревья бумаги", "опора+0,25 попр.", "опора g без дер.", "опора k без дер.", "опора m без дер.", "HAR-J K14", "K14, 2019 отдельно"]
    by = {x[1]: x for x in t}
    assert by["опора k без дер."][2:] == ["0,8000", "0,5000", "0,5000"] and by["опора m без дер."][2] == "0,8200"  # форма exp: у выбора форма G0, числа те же
    assert by["опора+0,25 попр."][2] == "0,6200" and by["деревья бумаги"][2] == "0,7100" and by["выбор"][2] == "0,6100"


def test_h1_other_construction_of_choice_is_shown_not_marked_missing():
    """На h1 обе конструкции — в выборе (роль vybor): строка «деревья бумаги» берёт число из неё, а не «нет ячеек» (баг первой сборки отчёта круга 9)."""
    r = [x for x in rows(1) if x["konstr"] != "12"] + [row(1, "T12_26gq12", "G0", "g·q", "12", 0.45, 0.71, 0.31)] + [x for x in rows(5) if x["konstr"] == "12"]  # на h5 та же ступень — «рядом»
    t = O.near_rows(r, {1: {"row": r[0], "status": "допущена", "gruppa": "g·q"}}, HARJ, GOALS, {s["stupen"]: (1, 5, 22) for s in r}, wide=True)
    by = {x[1]: x for x in t}
    assert by["деревья бумаги"][2:] == ["0,7100", "0,3100", "0,4500"] and "нет ячеек" not in {c for x in t for c in x}


def test_narrow_rows_keep_old_behaviour_for_round_8():
    assert [x[1] for x in near(False)] == ["выбор", "деревья бумаги", "опора+0,25 попр.", "HAR-J K14", "K14, 2019 отдельно"]  # справка круга 9 («k», «g», «m») — не группа «g·q»


def test_mutant_spravka_of_other_opory_lost_is_caught(monkeypatch):
    monkeypatch.setattr(O, "wide_rows", lambda *a: [])  # мутант: справки опор не выводятся
    assert len(near(True)) == 5 and "опора k без дер." not in [x[1] for x in near(True)]  # в первом тесте ожидаются восемь строк с тремя справками
