"""st30 (К9-Л3): мутанты правила выбора пойманы — «статус по чтению Б», «дополнительная цель не проверяется», «выбор по full вместо dev», «h5 и h22 выбраны с разными опорами».

Мутант — подмена одной функции `st30_pravilo`; сценарий немутированного кода даёт ожидаемый ответ, мутированный — другой (детектор ловит). Контроль: без подмены ответ тот же.
"""
from __future__ import annotations

import test_gl3v_xgbtik_st30_pravilo as T

from models_v2.gl3v.xgbtik import st30_pravilo as R


def scen_reading() -> tuple:
    """full: А 0,69 (≤ 0,700), Б 0,71 (> 0,700): по А допущена."""
    rows = [T.row(5, "S", "f", "k", "v100", 0.4, full_a=0.69, t19=0.3, full_b=0.71), T.row(22, "S", "f", "k", "v100", 0.6, 0.8, 0.4), T.row(1, "S1", "f", "k", "12", 0.3)]
    return T.pick(rows)[5]


def scen_extra_goal() -> tuple:
    """full 0,75 (≤ 0,930, но > 0,700): не допущена по дополнительной цели."""
    rows = [T.row(5, "S", "f", "k", "v100", 0.4, full_a=0.75, t19=0.3), T.row(22, "S", "f", "k", "v100", 0.6, 0.8, 0.4), T.row(1, "S1", "f", "k", "12", 0.3)]
    return T.pick(rows)[5]


def scen_dev_vs_full() -> tuple:
    """Лучшая по dev (0,40) имеет full 0,65, по full лучше другая форма (0,60 при dev 0,41)."""
    rows = [T.row(5, "S", "A", "k", "v100", 0.40, full_a=0.65, t19=0.3), T.row(5, "S", "B", "k", "v100", 0.41, full_a=0.60, t19=0.3),
            T.row(22, "S", "f", "k", "v100", 0.6, 0.8, 0.4), T.row(1, "S1", "f", "k", "12", 0.3)]
    return T.pick(rows)[5]


def scen_groups() -> tuple:
    got = T.pick(T.two_groups())
    return got[5][0], got[22][0]


def test_controls_unmutated():
    assert scen_reading() == ("S", "f", R.TAKEN) and scen_extra_goal() == ("S", "f", R.NOT_TAKEN) and scen_dev_vs_full() == ("S", "A", R.TAKEN) and scen_groups() == ("T12_25kv100", "T12_25kv100")


def test_mutant_status_by_reading_b(monkeypatch):
    monkeypatch.setattr(R, "full_of", lambda r: r["full_b"])
    assert scen_reading() != ("S", "f", R.TAKEN)


def test_mutant_extra_goal_not_checked(monkeypatch):
    orig = R.checks
    monkeypatch.setattr(R, "checks", lambda h, goals: [c for c in orig(h, goals) if c[0] != "full+"])
    assert scen_extra_goal() != ("S", "f", R.NOT_TAKEN)


def test_mutant_choice_by_full_instead_of_dev(monkeypatch):
    monkeypatch.setattr(R, "dev_of", lambda r: r["full_a"])
    assert scen_dev_vs_full() != ("S", "A", R.TAKEN)


def test_mutant_h5_h22_with_different_groups(monkeypatch):
    def independent(rows, rule, dev_ref):
        return None, {h: R.best([r for r in rows if r["h"] == h and r["konstr"] == rule["g_konstr"] and r["dop"]]) for h in R.HS_G}
    monkeypatch.setattr(R, "choose_g", independent)
    assert scen_groups() != ("T12_25kv100", "T12_25kv100")  # h5 берёт kp (лучший по dev), h22 — k
