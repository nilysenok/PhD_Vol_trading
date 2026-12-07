"""К11-Л3: правило выбора круга 11 (карточка п. 3–5) — известные ответы на синтетике.

Мир: опоры выбора lpc62g, lpc62k, lpc62m и подложенные `st`, `lpceg` (лучше всех по dev, но выбирать их нельзя). Допущенное значение — full 0,3 / 0,6 / 0,8 и 2019 0,2 / 0,3 / 0,4 (h1 / h5 / h22, цели ниже).
Известный ответ: средние отношения dev к K14 (0,29 / 0,38 / 0,52) — lpc62g 0,9669, lpc62k 0,9402, lpc62m 1,0189; выбор — lpc62k на всех трёх горизонтах, h5 — общие деревья v50, хотя у деревьев своей бумаги dev лучше."""
from __future__ import annotations

from test_gl3v_xgbtik_st30_pravilo import GOALS, REF, row

from models_v2.gl3v.xgbtik import st30_pravilo as R, st36_pravilo as Q

OK = {1: (0.3, 0.2), 5: (0.6, 0.3), 22: (0.8, 0.4)}  # (full А, 2019) допущенной пары
BAD = {1: (0.5, 0.3), 5: (0.8, 0.4), 22: (0.9, 0.5)}  # не допущенной: превышены цели


def r(o: str, h: int, konstr: str, dev: float, adm: bool = True, form: str = "T2a", **kw) -> dict:
    fa, t19 = (OK if adm else BAD)[h]
    return row(h, f"T28{o}{konstr}", form, o, konstr, dev, **{"full_a": fa, "t19": t19, **kw})


def world() -> list:
    return [
        r("lpc62g", 1, "v50", 0.2800), r("lpc62g", 1, "b25", 0.27995), r("lpc62g", 5, "v25", 0.38), r("lpc62g", 5, "v75", 0.37), r("lpc62g", 5, "b50", 0.30), r("lpc62g", 22, "v100", 0.50),
        r("lpc62k", 1, "v100", 0.2700), r("lpc62k", 5, "v50", 0.36), r("lpc62k", 5, "b25", 0.30), r("lpc62k", 22, "v50", 0.49), r("lpc62k", 22, "b25", 0.40),
        r("lpc62m", 1, "v25", 0.3000), r("lpc62m", 5, "v50", 0.33), r("lpc62m", 22, "v50", 0.60),
        *[r(o, h, "v100", 0.20) for o in ("st", "lpceg") for h in (1, 5, 22)], *[r(o, h, "b25", 0.19) for o in ("st", "lpceg") for h in (1, 5, 22)],
    ]


def pick(rows=None, goals=GOALS) -> dict:
    out = R.choose(rows or world(), 11, goals, REF)
    return {h: (v["row"]["gruppa"], v["row"]["konstr"], v["status"]) if v["row"] else None for h, v in out.items()}


def test_known_answer_one_opora_common_trees_on_h5_h22():
    assert pick() == {1: ("lpc62k", "v100", "допущена"), 5: ("lpc62k", "v50", "допущена"), 22: ("lpc62k", "v50", "допущена")}


def test_ratio_known_values():
    by = Q.by_opora(R.mark(world(), GOALS), GOALS)
    got = {o: round(Q.ratio(p, REF), 4) for o, p in by.items()}
    assert got == {"lpc62g": 0.9669, "lpc62k": 0.9402, "lpc62m": 1.0189}


def test_st_and_lpceg_never_in_choice_even_if_best():
    assert all(g in Q.SIX for g, _, _ in pick().values()) and Q.only_six(world()) != world() and not {r["gruppa"] for r in Q.only_six(world())} & set(Q.SPRAVKI)


def test_share_and_form_are_own_on_each_horizon():
    rows = world() + [r("lpc62k", 22, "v75", 0.47, form="T2c40")]
    got = R.choose(rows, 11, GOALS, REF)
    assert (got[5]["row"]["konstr"], got[5]["row"]["forma"]) == ("v50", "T2a") and (got[22]["row"]["konstr"], got[22]["row"]["forma"]) == ("v75", "T2c40")


def test_h1_tie_goes_to_common_trees_but_clear_gain_to_own_bumaga():
    assert pick([x for x in world() if x["gruppa"] == "lpc62g"])[1][1] == "v50"  # b25 лучше на 0,018 % — ничья
    rows = [x for x in world() if x["gruppa"] == "lpc62g"] + [r("lpc62g", 1, "b75", 0.2790)]  # лучше на 0,36 %
    assert pick(rows)[1][1] == "b75"


def test_not_admitted_pair_is_skipped_even_if_better_by_dev():
    rows = world() + [r("lpc62k", 5, "v25", 0.30, adm=False)]
    assert pick(rows)[5][1] == "v50"


def test_complete_opora_beats_incomplete_with_better_mean():
    rows = [x for x in world() if x["gruppa"] != "lpc62k"] + [r("lpc62k", 1, "v100", 0.2), r("lpc62k", 5, "v100", 0.3, adm=False), r("lpc62k", 22, "v100", 0.4)]
    assert {g for g, _, _ in pick(rows).values()} == {"lpc62g"}  # lpc62k лучше по dev всюду, но не допущена на h5


def fallback_world() -> list:
    """Полных опор нет. lpc62g: допущена на h1 и h5, не допущена на h22 (full и full+ взяты, 2019 нет) — 2 + 3 + 2 = 7 целей из 8; l0c62g: допущена только на h22 — 0 + 1 + 3 = 4; lpc62k: нигде — 0 + 1 + 1 = 2."""
    t19_bad = {"t19": 0.5}
    return [r("lpc62g", 1, "v50", 0.28), r("lpc62g", 5, "v50", 0.37), r("lpc62g", 22, "v50", 0.50, **t19_bad),
            r("l0c62g", 1, "v50", 0.20, adm=False), r("l0c62g", 5, "v50", 0.20, adm=False), r("l0c62g", 22, "v50", 0.30),
            r("lpc62k", 1, "v50", 0.20, adm=False), r("lpc62k", 5, "v50", 0.20, adm=False), r("lpc62k", 22, "v50", 0.20, adm=False)]


def test_fallback_takes_opora_with_most_goals_and_marks_not_taken():
    by = Q.by_opora(R.mark(fallback_world(), GOALS), GOALS)
    assert {o: sum(c["taken"] for c in p.values()) for o, p in by.items()} == {"lpc62g": 7, "l0c62g": 4, "lpc62k": 2}
    got = pick(fallback_world())
    assert got == {1: ("lpc62g", "v50", "допущена"), 5: ("lpc62g", "v50", "допущена"), 22: ("lpc62g", "v50", "цель не взята")}
    assert not R.choose(fallback_world(), 11, GOALS, REF)[22]["complete"] and R.choose(world(), 11, GOALS, REF)[22]["complete"]


def test_fallback_equal_goals_goes_to_smaller_mean_ratio():
    rows = [x for x in fallback_world() if x["gruppa"] == "lpc62g"] + [{**x, "gruppa": "lpc62k", "stupen": x["stupen"].replace("lpc62g", "lpc62k"), "dev": x["dev"] * 0.9} for x in fallback_world() if x["gruppa"] == "lpc62g"]
    assert {g for g, _, _ in pick(rows).values()} == {"lpc62k"}  # то же число целей, dev меньше


def test_no_opora_with_pairs_on_three_horizons_gives_empty_choice():
    out = R.choose([r("lpc62g", 1, "v50", 0.28), r("lpc62g", 5, "v50", 0.37)], 11, GOALS, REF)
    assert all(v["row"] is None and v["status"] == "цель не взята" for v in out.values())


def test_reading_b_and_additional_goal_decide_admission_known_values():
    a = r("lpc62g", 5, "v50", 0.37, full_a=0.69, full_b=0.95)
    assert R.dopusk(a, GOALS)[0]  # чтение Б не участвует
    assert not R.dopusk({**a, "full_a": 0.75}, GOALS)[0]  # full+ 0,700 проверяется
