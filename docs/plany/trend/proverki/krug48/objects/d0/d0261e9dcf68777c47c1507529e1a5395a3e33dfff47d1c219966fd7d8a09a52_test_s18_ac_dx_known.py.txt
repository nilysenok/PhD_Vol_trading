"""AC-DX-T (Ж-271 п. 1): известный ответ на маленьком искусственном CSV (2 сценария × 4 повтора) и подложенные ошибки (оракул-уровень).
Ответы ниже выписаны руками (t_{0,95;3} = 2,3533634; hi90 = mean + t·sd/√4), оракул `s18_ac_dx_helpers` проверяется на них, затем каждый мутант обязан
менять числа/ответ на этих данных (иначе контроль силы пуст, № 184). Сверка боевого `ac_dx` с тем же оракулом — `test_s18_ac_dx_real.py`. Ничего не пишется."""
import math

import pytest

import s18_ac_dx_helpers as H

S = H.SYN
T = 2.3533634348018264


def ser(sc, lv, v=None):
    return H.series(S, sc, lv, v)


def test_known_numbers_scenario_A_level_F():
    s = ser("A", "F")
    d = H.stats_of(s["d.AM"])
    assert list(s["d.AM"]) == [1, 2, 1, 2] and list(s["d.AMT"]) == [1, 1, 1, 1]
    assert d["mean"] == 1.5 and d["sd"] == pytest.approx(math.sqrt(1 / 3)) and d["median"] == 1.5
    assert d["hi90"] == pytest.approx(1.5 + T * math.sqrt(1 / 3) / 2) and d["frac_neg"] == 0.0
    assert list(s["a.old"]) == [-2] * 4 and list(s["a.new"]) == [-2, -3, -2, -3] and list(s["inter"]) == [0, -1, 0, -1]
    assert (d["min"], d["max"], d["q25"], d["q75"]) == (1, 2, 1.0, 2.0)
    assert H.stats_of(s["inter"])["mean"] == -0.5 and H.stats_of(s["a.new"])["frac_pos"] == 0.0


def test_known_layer_difference_F_minus_Ffr():
    dF, dFr = ser("A", "F")["d.AM"], ser("A", "F_fr")["d.AM"]
    assert list(dF - dFr) == [2.0, 2.5, 2.0, 2.5]


def test_known_answers_all_three_outcomes():
    assert H.answer(ser("A", "F")) == "ухудшает"                              # hi(AMT) = 1 > 0
    assert H.answer(ser("B", "F")) == "улучшает оба, уменьшая преимущество"   # hi(AM) < 0, hi(AMT) < 0, hi(inter) < 0
    assert H.answer(ser("A", "F_fr")) == "не различимо"                       # оба d < 0, но a(new) − a(old) > 0 (hi 0,53)
    assert H.stats_of(ser("A", "F_fr")["inter"])["hi90"] > 0


def test_worse_has_priority_over_improves():
    s = {"d.AM": H.np.array([-1.0, -1.1, -0.9, -1.0]), "d.AMT": H.np.array([5.0, 5.1, 4.9, 5.0]), "inter": H.np.array([-1.0] * 4) + H.np.array([0, .1, -.1, 0])}
    assert H.answer(s) == "ухудшает"


MUTANTS = {
    "sign_a": lambda sc, lv: ser(sc, lv, "sign_a")["a.new"].tolist() != ser(sc, lv)["a.new"].tolist(),
    "swap_F_Ffr": lambda sc, lv: ser(sc, lv, "swap")["d.AM"].tolist() != ser(sc, lv)["d.AM"].tolist(),
    "ratio_of_means": lambda sc, lv: ser(sc, lv, "ratio")["d.AM"].tolist() != ser(sc, lv)["d.AM"].tolist(),
    "drop_repeat": lambda sc, lv: H.stats_of(ser(sc, lv, "drop_rep")["d.AM"])["mean"] != H.stats_of(ser(sc, lv)["d.AM"])["mean"],
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutation_changes_numbers(name):
    assert MUTANTS[name]("A", "F"), name


def test_mutation_sign_of_a_changes_interaction_sign_and_a_answer():
    assert H.answer(ser("B", "F", "sign_a"), "sign_a") != H.answer(ser("B", "F"))


def test_mutation_swap_levels_changes_answers():
    assert [H.answer(ser("A", lv, "swap"), "swap") for lv in ("F", "F_fr")] != [H.answer(ser("A", lv)) for lv in ("F", "F_fr")]


def test_mutation_ddof0_changes_sd_and_hi():
    d = ser("A", "F")["d.AM"]
    assert H.stats_of(d, 0)["sd"] != H.stats_of(d)["sd"] and H.stats_of(d, 0)["hi90"] < H.stats_of(d)["hi90"]


def test_mutation_no_condition_on_interaction_changes_answer():
    assert H.answer(ser("A", "F_fr"), cond=False) != H.answer(ser("A", "F_fr"))


def test_mutation_ratio_of_means_is_constant_across_repeats():
    d = ser("A", "F", "ratio")["d.AM"]
    assert H.stats_of(d)["sd"] == 0 and H.stats_of(ser("A", "F")["d.AM"])["sd"] > 0
