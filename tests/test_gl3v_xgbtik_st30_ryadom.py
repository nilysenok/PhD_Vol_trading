"""К11-Л3: раздел «Рядом» отчёта круга — строки «опора … без дер.» показываются в ЛУЧШЕЙ ПО DEV форме своей ступени (круги ≥ 10), а не в форме выбора (ошибка круга 10: для всех опор стояла T2v).
Известный ответ: у опоры `lp62g` на h5 формы T2v (dev 0,5047, full 0,6681) и T2c40 (dev 0,5030, full 0,7000): в строке — числа T2c40; у `st` лучшая — T2v (она же форма выбора).
Круги 8 и 9 (best_form=False) остаются прежними: форма выбора (у G0 — exp). Мутант: форма выбора для всех опор — пойман."""
from __future__ import annotations

from test_gl3v_xgbtik_st30_pravilo import GOALS, row

from models_v2.gl3v.xgbtik import st30_report as O

HARJ = {h: {"full_a": 0.7, "t19": 0.4, "dev": 0.38} for h in (1, 5, 22)}
GOALS_ALL = {**GOALS, **{("harj_2019_otdelno", h): 0.41 for h in (1, 5, 22)}}


def world() -> list:
    sel = row(5, "T12_27lp62kv100", "T2v", "lp62k", "v100", 0.4149, 0.7583, 0.3730)
    sp = lambda o, f, dev, fa, t: row(5, f"T27{o}_0", f, o, "0", dev, fa, t, rol="spravka")  # noqa: E731
    return [sel, sp("lp62g", "T2v", 0.5047, 0.6681, 0.4466), sp("lp62g", "T2c40", 0.5030, 0.7000, 0.4400), sp("lp62g", "exp", 0.5747, 0.9, 0.6),
            sp("st", "T2v", 0.5014, 0.6380, 0.3944), sp("st", "T2c40", 0.5020, 0.6500, 0.4000),
            row(5, "T12_27stv100", "T2v", "st", "v100", 0.3992, 0.7050, 0.3714, rol="ryadom"), row(5, "T12_27stv100", "T2a", "st", "v100", 0.3990, 0.7100, 0.3800, rol="ryadom")]


def near(best_form: bool) -> dict:
    rows = world()
    chosen = {5: {"row": rows[0], "status": "допущена", "gruppa": "lp62k"}}
    stage_hs = {r["stupen"]: (5,) for r in rows}
    out = O.near_rows(rows, chosen, HARJ, GOALS_ALL, stage_hs, wide=True, best_form=best_form)
    return {r[1]: r[2:] for r in out}


def test_spravka_rows_in_best_dev_form_known_answer():
    got = near(True)
    assert got["опора lp62g без дер."] == ["0,7000", "0,4400", "0,5030"]  # T2c40: лучшая по dev
    assert got["опора st без дер."] == ["0,6380", "0,3944", "0,5014"]  # T2v
    assert got["st: общие деревья"] == ["0,7050", "0,3714", "0,3992"]  # пары на st — в форме выбора, как прежде


def test_old_circles_keep_form_of_choice():
    got = near(False)
    assert got["опора lp62g без дер."] == ["0,6681", "0,4466", "0,5047"] and got["опора st без дер."] == ["0,6380", "0,3944", "0,5014"]


def test_mutant_form_of_choice_for_all_is_caught(monkeypatch):
    monkeypatch.setattr(O, "best_dev_rows", lambda rows: {r["stupen"]: r for r in rows if r["forma"] == "T2v"})
    assert near(True)["опора lp62g без дер."] != ["0,7000", "0,4400", "0,5030"]  # известный ответ нарушен — первый тест упал бы


def test_mode_by_circle():
    assert [O.near_mode(k) for k in (8, 9, 10, 11)] == [(False, False), (True, False), (True, True), (True, True)]
