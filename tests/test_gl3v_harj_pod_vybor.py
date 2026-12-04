"""HARJ-POD: мера близости D и правило выбора (журнал, «Блок 4», п. 1–5): D — наибольшее по модулю из ШЕСТИ отклонений; меньшая D лучше; при разнице D меньше 0,1 п.п. — меньшая R; планки; вторая картина по горизонтам.
Числа — на построенных отклонениях (известный ответ). Мутанты — копия модуля с подложенной правкой — обязаны уронить проверку."""
from __future__ import annotations

import pytest

from models_v2.gl3v.harj_pod import pd_metr as M, pd_spec as S, pd_vybor as V
from tests.s_harj_pod_kit import killed, load_mutant

H = S.HORIZONS
GF, GT = S.FULL_GOAL, S.TEST_GOAL


def nums(dF=(0, 0, 0), dT=(0, 0, 0)):
    """full и тест 2019 с заданными отклонениями от целей, %."""
    return {h: GF[h] * (1 + d / 100) for h, d in zip(H, dF)}, {h: GT[h] * (1 + d / 100) for h, d in zip(H, dT)}


def cell_(mod, cid, dF=(0, 0, 0), dT=(0, 0, 0), dev=0.5, order=0):
    f, t = nums(dF, dT)
    return mod.make(cid, f, t, {h: dev * GF[h] for h in H}, order, 6)  # R = 3 · dev


def check_D(metr) -> None:
    f, t = nums(dT=(0, 0, -7.0))
    assert abs(metr.dist(f, t) - 7.0) < 1e-9, "D берёт все шесть: максимум в шестом числе"
    f, t = nums(dF=(-4.2, -4.4, -3.7), dT=(-3.2, -6.2, -3.6))
    assert abs(metr.dist(f, t) - 6.2) < 1e-9, "исходная точка журнала: D = 6,2 %"
    f, t = nums(dF=(0, 0, 1.0), dT=(0, 0, 0))
    assert abs(metr.dist_h(f, t, 22) - 1.0) < 1e-9 and metr.dist_h(f, t, 1) < 1e-9


def test_distance_uses_all_six_numbers():
    check_D(M)


def test_mutant_distance_over_five_numbers():
    m = load_mutant("models_v2.gl3v.harj_pod.pd_metr", "max(abs(v) for v in deviations(full, test).values())", "max(abs(v) for v in list(deviations(full, test).values())[:5])", "d5")
    assert killed(check_D, m)


def test_bands_boundaries_included():
    assert [M.band(x) for x in (6.2, 5.01, 5.0, 4.0, 3.0, 2.5, 2.0, 1.0)] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_deviation_signs_and_percent():
    assert M.pct(0.45, 0.5) == pytest.approx(-10.0) and M.pct(0.55, 0.5) == pytest.approx(10.0)
    assert M.r_value({h: GF[h] for h in H}) == pytest.approx(3.0)


def check_rule(mod) -> None:
    a = cell_(mod, "A", dF=(5.00, 0, 0), dev=0.60)  # D = 5,00; R = 1,8
    b = cell_(mod, "B", dF=(5.05, 0, 0), dev=0.40)  # D = 5,05 (разница 0,05 < 0,1) и меньшая R → лучше A
    c = cell_(mod, "C", dF=(5.30, 0, 0), dev=0.10)  # D = 5,30 (разница 0,30 ≥ 0,1) → в группу не входит, хотя R наименьшая
    assert mod.select([a, b, c])["main"]["id"] == "B", "равенство до 0,1 п.п. → меньшая R"
    d = cell_(mod, "D", dF=(5.10, 0, 0), dev=0.10)  # разница ровно 0,1 → не равенство
    assert mod.select([a, d])["main"]["id"] == "A", "разница 0,1 п.п. — это не «меньше 0,1»: решает D"
    assert mod.select([a, c])["main"]["id"] == "A"
    e = cell_(mod, "E", dT=(0, 0, -5.00), dev=0.6)
    f = cell_(mod, "F", dF=(-4.0, -4.0, -4.0), dT=(-3.0, -3.0, -3.0), dev=0.9)
    assert mod.select([e, f])["main"]["id"] == "F", "выбор по D (шесть чисел), а не по отклонению full"


def test_selection_rule_group_and_r_tiebreak():
    check_rule(V)


MUT = [("порог равенства 0", "S.EQ_PP - 1e-12", "0.0"), ("при равенстве лучшая по D, не по R", "def key(c: dict) -> tuple:\n    return (c[\"R\"], c[\"D\"], c[\"order\"])", "def key(c: dict) -> tuple:\n    return (c[\"D\"], c[\"R\"], c[\"order\"])"),
       ("выбор по full-отклонению вместо D", '"D": M.dist(full, test)', '"D": max(abs(M.pct(full[h], S.FULL_GOAL[h])) for h in S.HORIZONS)'), ("порог равенства 0,2", "S.EQ_PP - 1e-12", "0.2")]


@pytest.mark.parametrize("title,old,new", MUT, ids=[m[0] for m in MUT])
def test_selection_mutants(title, old, new):
    assert killed(check_rule, load_mutant("models_v2.gl3v.harj_pod.pd_vybor", old, new, "sel"))


def test_prior_best_in_pool_and_circle_improvement():
    prior = V.make("PRIOR", *nums(dF=(0, 0, 0), dT=(0, -6.2, 0)), {h: 0.5 * GF[h] for h in H}, 0, 5)
    ok = V.select([cell_(V, "X", dF=(3.0, 0, 0))], prior)
    assert ok["main"]["id"] == "X" and ok["improved"] is True and abs(ok["gain"] - 3.2) < 1e-9
    same = V.select([cell_(V, "Y", dF=(6.15, 0, 0))], prior)  # лучше всего на 0,05 п.п.: улучшением не считается
    assert same["improved"] is False and same["main"]["id"] in ("Y", "PRIOR")
    worse = V.select([cell_(V, "Z", dF=(9.0, 0, 0))], prior)
    assert worse["main"]["id"] == "PRIOR" and len(worse["cells"]) == 2 and worse["improved"] is False
    dup = V.select([cell_(V, "PRIOR", dF=(3.0, 0, 0))], prior)  # та же клетка в круге и в прежних — один экземпляр
    assert len(dup["cells"]) == 1


def test_second_picture_shown_only_when_clearly_closer():
    a = cell_(V, "A", dF=(0, 0, 0), dT=(0, -6.0, 0))  # D = 6,0; ближе всего h1 и h22
    b = cell_(V, "B", dF=(0, 0, 0), dT=(0, 0, -3.0), order=1)
    c = cell_(V, "C", dF=(0, 0, 4.0), dT=(-4.0, 0, 0), order=2)
    s = V.select([a, b, c])
    assert s["main"]["id"] == "B"  # D: B 3,0; C 4,0; A 6,0
    two = s["second"]
    assert {h: x["id"] for h, x in two["by_h"].items()} == {1: "A", 5: "B", 22: "A"}
    assert abs(two["D2"]) < 1e-9 and two["show"] is True, "по горизонтам все три числа точны, а основная D = 3 %"
    mild = V.select([cell_(V, "P", dT=(0, 0, -3.0)), cell_(V, "Q", dT=(0, 0, -2.8), order=1)])
    assert mild["second"]["show"] is False
