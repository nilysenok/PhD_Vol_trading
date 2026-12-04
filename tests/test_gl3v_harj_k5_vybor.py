"""HARJ-K5, правило выбора (карточка круга 5, разд. 4; круга 3, 4.1): (а) A не пусто — лучшая по dev среди попавших на full, а не лучшая по full; клетка вне коридора с лучшим dev не выбирается;
(б) равный R (dev окон 6 и 7 лет тождествен расширяющемуся) — порядок предпочтений: меньше параметров, затем более длинное окно, затем пересекающиеся окна; (в) A пусто — картины 1 и 2 по всем ступеням кругов 3–5;
(г) границы включаются; недопущенная клетка в A не входит. Мутанты — копия `k5_vybor` или `k5_spec` с одной правкой."""
from __future__ import annotations

import pytest

from models_v2.gl3v.harj_k5 import k5_spec as S, k5_vybor as V
from tests.test_gl3v_harj_k3_kit import load_mutant
from tests.test_gl3v_harj_k4_dvizhok import by_assert

H = S.HORIZONS
VYB, SPEC = "models_v2.gl3v.harj_k5.k5_vybor", "models_v2.gl3v.harj_k5.k5_spec"
T0 = (0.30, 0.40, 0.55)


def row(order: int, dev: tuple, full: tuple, adm: bool = True, param: int = 9, tie: tuple | None = None) -> dict:
    return {"adm": adm, "dev": dict(zip(H, dev)), "full": dict(zip(H, full)), "param": param, "order": order, "tie": tie or (param, 0, False)}


def grid_a() -> dict:
    """X и Y в коридоре на всех трёх; X лучше по dev, но дальше от цели на full; Z лучше по dev, но выше коридора на h5; W не допущена."""
    return {"X": row(0, (0.30, 0.40, 0.55), (0.47, 0.76, 0.93)), "Y": row(1, (0.31, 0.41, 0.56), (0.48, 0.74, 0.90)), "Z": row(2, (0.20, 0.30, 0.40), (0.48, 0.80, 0.90)),
            "W": row(3, (0.10, 0.10, 0.10), (0.48, 0.74, 0.90), adm=False)}


def check_a(mod) -> None:
    s = mod.select(grid_a())
    assert s["A"] == ["X", "Y"] and s["single"] == "X", "среди попавших — лучшая по dev (Z вне коридора на h5; W не допущена)"
    t = grid_a()
    t["X"]["full"] = {1: 0.47, 5: 0.76, 22: 0.80}  # X выбывает по full
    assert mod.select(t)["single"] == "Y"


IN = (0.48, 0.74, 0.90)


def tie_world(spec) -> dict:
    """Клетки с ОДИНАКОВЫМ dev (как окна 6 и 7 лет и расширяющееся) и своим порядком предпочтений из `spec.tie` по настоящим полям клеток; порядок таблицы — обратный предпочтению."""
    cells = [spec.BY_ID["K3.S3k"], spec.build_cell(5, 7, False), spec.build_cell(5, 6, False), spec.build_cell(5, 7, True), spec.build_cell(1, 7, False), spec.build_cell(1, 5, False)]
    return {c.n if c.id.startswith("K5.") else "S3k": row(len(cells) - i, T0, IN, param=c.param, tie=spec.tie(c)) for i, c in enumerate(cells)}


def check_tie(vyb, spec) -> None:
    t = tie_world(spec)
    assert set(t) == {"S3k", "k5-W7", "k5-W6", "k5-N-W7", "k1-W7", "k1-W5"}
    assert vyb.select(t)["single"] == "k1-W7", "равный R: меньше параметров на тикер (5 против 9), среди них — более длинное окно (7 против 5)"
    del t["k1-W7"], t["k1-W5"]
    assert vyb.select(t)["single"] == "S3k", "расширяющееся — самое длинное окно"
    del t["S3k"]
    assert vyb.select(t)["single"] == "k5-W7", "окно 7 лет длиннее 6; пересекающиеся раньше непересекающихся при равном окне"
    del t["k5-W7"]
    assert vyb.select(t)["single"] == "k5-N-W7", "более длинное окно раньше, чем пересекающиеся окна компонент (окно 7 непересекающиеся против окна 6 пересекающиеся)"
    assert vyb.select({k: v for k, v in t.items() if k != "k5-N-W7"})["single"] == "k5-W6"
    u = {"nov": row(0, T0, IN, tie=(9, -7, True)), "ovl": row(1, T0, IN, tie=(9, -7, False))}
    assert vyb.select(u)["single"] == "ovl", "при равном окне — пересекающиеся окна компонент"
    u["ovl"]["dev"] = {h: v + 1e-13 for h, v in u["ovl"]["dev"].items()}
    assert vyb.select(u)["single"] == "ovl", "R равны до 12 знаков — шум округления порядок не решает"
    u["ovl"]["dev"] = {h: v + 1e-6 for h, v in u["ovl"]["dev"].items()}
    assert vyb.select(u)["single"] == "nov", "заметно меньший R решает раньше порядка предпочтений"


def grid_b() -> tuple:
    """Ни одна из клеток решётки не попала на всех трёх; ступень круга 3 «K3.S1» — лучшая по dev на h22 среди попавших."""
    t28 = {"P": row(0, (0.30, 0.40, 0.55), (0.48, 0.74, 1.00)), "Q": row(1, (0.31, 0.41, 0.50), (0.60, 0.90, 0.90)), "S": row(2, (0.35, 0.45, 0.60), (0.46, 0.60, 0.80))}
    return t28, {**t28, "K3.S1": row(3, (0.50, 0.60, 0.20), (0.40, 0.90, 0.90))}


def check_b(mod) -> None:
    t28, t_all = grid_b()
    s = mod.select(t28, t_all)
    assert s["single"] is None and s["A"] == []
    assert s["pic1"][1]["chosen"] == "P" and s["pic1"][5]["chosen"] == "P" and s["pic1"][22]["chosen"] == "K3.S1", "картины — по всем ступеням кругов 3–5"
    assert s["pic2"]["m"] == 2 and s["pic2"]["chosen"] == "P" and set(s["pic2"]["misses"]) == {22}
    t_all["Q"]["full"][22] = 1.10
    t_all["K3.S1"]["full"][22] = 1.20
    p = mod.select(t28, t_all)["pic1"][22]
    assert p["chosen"] is None and p["above"] == "P" and p["below"] == "S", "нет попавших: сверху — наименьшая выше коридора, снизу — наибольшая ниже"


def check_c(mod) -> None:
    for h, (lo, hi) in S.CORRIDOR.items():
        assert mod.in_corridor(h, lo) and mod.in_corridor(h, hi), "границы коридора включаются"
        assert not mod.in_corridor(h, lo - 1e-9) and not mod.in_corridor(h, hi + 1e-9)
    assert mod.in_corridor(5, 0.76) and mod.in_corridor(22, 0.94) and not mod.in_corridor(1, 0.45)
    assert mod.in_corridor(1, 0.456) and mod.in_corridor(1, 0.504) and mod.in_corridor(5, 0.703) and mod.in_corridor(5, 0.777) and mod.in_corridor(22, 0.855) and mod.in_corridor(22, 0.945)


@pytest.mark.parametrize("check", [check_a, check_b, check_c], ids=["a", "b", "c"])
def test_rule_on_real_module(check):
    check(V)


def test_tie_order_on_real_modules():
    check_tie(V, S)


MUT = [("выбор по full среди попавших", 'r = t[sid]["dev"][h] if h else r_key(t[sid]["dev"])', 'r = t[sid]["full"][h] if h else r_key(t[sid]["full"])', check_a),
       ("граница исключается", "return lo <= q <= hi", "return lo < q < hi", check_c), ("коридор только вниз", "return lo <= q <= hi", "return lo <= q <= TARGET[h]", check_c),
       ("картина 1: лучшая по full", "min(Ah, key=lambda i: _rank(t, i, h))", 'min(Ah, key=lambda i: t[i]["full"][h])', check_b),
       ("картины только по клеткам решётки", "t_all if t_all is not None else t28", "t28", check_b), ("A без допуска", 'adm = [i for i in t28 if t28[i]["adm"]]', "adm = list(t28)", check_a),
       ("ключ R — только h22", "return sum(dev[h] / TARGET[h] for h in H)", "return sum(dev[h] / TARGET[h] for h in H) * 0 - dev[22]", check_a)]


@pytest.mark.parametrize("title,old,new,check", MUT, ids=[m[0] for m in MUT])
def test_mutants(title, old, new, check):
    assert by_assert(check, load_mutant(VYB, old, new, "v5"))


def test_tie_mutants_in_rule():
    for title, old, new in [("порядок предпочтений убран", "return (round(r, R_DIGITS), *t[sid][\"tie\"], t[sid][\"order\"])", "return (round(r, R_DIGITS), t[sid][\"order\"])"),
                            ("равенство R по точному значению", "round(r, R_DIGITS)", "r"), ("порядок таблицы раньше предпочтений", "*t[sid][\"tie\"], t[sid][\"order\"]", "t[sid][\"order\"], *t[sid][\"tie\"]")]:
        assert by_assert(check_tie, load_mutant(VYB, old, new, "t5"), S), title


def test_tie_mutants_in_spec():
    for title, old, new in [("короткое окно предпочтительнее", "-(st.window or 10_000)", "(st.window or 10_000)"), ("непересекающиеся окна предпочтительнее", "return (st.param, -(st.window or 10_000), st.nov)", "return (st.param, -(st.window or 10_000), not st.nov)"),
                            ("больше параметров предпочтительнее", "return (st.param,", "return (-st.param,"), ("расширяющееся — самое короткое", "(st.window or 10_000)", "(st.window or 0)")]:
        assert by_assert(check_tie, V, load_mutant(SPEC, old, new, "ts5")), title
