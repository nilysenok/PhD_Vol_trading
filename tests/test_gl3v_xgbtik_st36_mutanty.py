"""К11-Л3: мутанты правила круга 11 — каждый подложенный дефект даёт иной ответ, чем известный (мир и ответ — `test_gl3v_xgbtik_st36_pravilo`).
Мутанты: h5 и h22 на разных опорах; h5 — деревья своей бумаги; выбор попал на `st` / `lpceg`; при отсутствии полной опоры — первая по алфавиту; допуск по чтению Б; дополнительная цель не проверяется."""
from __future__ import annotations

from test_gl3v_xgbtik_st30_pravilo import GOALS
from test_gl3v_xgbtik_st36_pravilo import fallback_world, pick, r, world

from models_v2.gl3v.xgbtik import st30_pravilo as R, st36_pravilo as Q

RIGHT = {1: ("lpc62k", "v100", "допущена"), 5: ("lpc62k", "v50", "допущена"), 22: ("lpc62k", "v50", "допущена")}


def test_baseline_is_right():
    assert pick() == RIGHT


def test_mutant_h5_and_h22_on_different_opory(monkeypatch):
    def per_h_best(by, o, h):  # на h5 и h22 — лучшая по dev опора горизонта, а не общая
        return by[o][h] if h == 1 else min((p[h] for p in by.values()), key=lambda c: c["row"]["dev"])
    monkeypatch.setattr(Q, "pick_row", per_h_best)
    got = pick()
    assert got != RIGHT and got[5][0] == "lpc62m" and got[22][0] == "lpc62k"  # h5 ушёл на другую опору


def test_mutant_h5_takes_own_bumaga_trees(monkeypatch):
    monkeypatch.setattr(Q, "pool_h", lambda rows, o, h: [x for x in rows if x["gruppa"] == o and x["h"] == h and Q.kind(x) in ("v", "b")])
    got = pick()
    assert got != RIGHT and got[5][1].startswith("b")  # b25 / b50 лучше по dev, чем v: правильное правило их не берёт


def test_mutant_choice_landed_on_st_or_lpceg(monkeypatch):
    monkeypatch.setattr(Q, "only_six", lambda rows: rows)
    got = pick()
    assert got != RIGHT and {g for g, _, _ in got.values()} <= set(Q.SPRAVKI)


def test_mutant_no_complete_opora_takes_first_alphabetically(monkeypatch):
    right = pick(fallback_world())
    monkeypatch.setattr(Q, "rank_fallback", lambda by, dev_ref: min(by))
    got = pick(fallback_world())
    assert got != right and {g for g, _, _ in got.values()} == {"l0c62g"} and {g for g, _, _ in right.values()} == {"lpc62g"}


def test_mutant_admission_by_reading_b(monkeypatch):
    rows = [x if not (x["gruppa"] == "lpc62k" and x["h"] == 5) else {**x, "full_b": 0.95} for x in world()]
    assert pick(rows) == RIGHT  # чтение Б правило не читает
    monkeypatch.setattr(R, "full_of", lambda x: x["full_b"])
    got = pick(rows)
    assert got != RIGHT and got[5][0] != "lpc62k"  # допуск по Б (0,95 > 0,700) выбил бы lpc62k на h5


def test_mutant_additional_goal_not_checked(monkeypatch):
    rows = world() + [r("lpc62k", 5, "v25", 0.30, full_a=0.75)]  # full 0,75: цель 0,930 взята, дополнительная 0,700 — нет
    assert pick(rows) == RIGHT
    monkeypatch.setattr(R, "checks", lambda h, goals: [("full", "full", goals[("full", h)]), ("2019", "t19", goals[("test2019", h)])])
    got = pick(rows)
    assert got != RIGHT and got[5][1] == "v25"
