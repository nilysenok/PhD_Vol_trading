"""HARJ-K4, правило выбора (карточка круга 4, разд. 4; круга 3, 4.1): (а) A не пусто — лучшая по dev среди попавших на full, а не лучшая по full; клетка вне коридора с лучшим dev не выбирается;
(б) A пусто — картины 1 и 2 по ВСЕМ ступеням кругов 3 и 4 (лучшая для горизонта может быть ступенью круга 3); (в) границы включаются; недопущенная клетка в A не входит. Мутанты — копия `k4_vybor` с одной правкой."""
from __future__ import annotations

import pytest

from models_v2.gl3v.harj_k4 import k4_spec as S, k4_vybor as V
from tests.test_gl3v_harj_k3_kit import killed, load_mutant

H = S.HORIZONS
VYB = "models_v2.gl3v.harj_k4.k4_vybor"


def row(order: int, dev: tuple, full: tuple, adm: bool = True, param: int = 9) -> dict:
    return {"adm": adm, "dev": dict(zip(H, dev)), "full": dict(zip(H, full)), "param": param, "order": order}


def grid_a() -> dict:
    """X и Y в коридоре на всех трёх; X лучше по dev, но дальше от цели на full; Z лучше по dev, но выше коридора на h5; W допущена нет."""
    return {"X": row(0, (0.30, 0.40, 0.55), (0.47, 0.76, 0.93)), "Y": row(1, (0.31, 0.41, 0.56), (0.48, 0.74, 0.90)), "Z": row(2, (0.20, 0.30, 0.40), (0.48, 0.80, 0.90)),
            "W": row(3, (0.10, 0.10, 0.10), (0.48, 0.74, 0.90), adm=False)}


def check_a(mod) -> None:
    s = mod.select(grid_a())
    assert s["A"] == ["X", "Y"] and s["single"] == "X", "среди попавших — лучшая по dev (Z вне коридора на h5; W не допущена)"
    t = grid_a()
    t["X"]["full"] = {1: 0.47, 5: 0.76, 22: 0.80}  # X выбывает по full
    assert mod.select(t)["single"] == "Y"
    t2 = grid_a()
    t2["Y"]["dev"] = dict(t2["X"]["dev"])  # равный R: меньше параметров, затем порядок
    t2["Y"]["param"] = 5
    assert mod.select(t2)["single"] == "Y"


def grid_b() -> tuple:
    """Ни одна из клеток решётки не попала на всех трёх; ступень круга 3 «K3.S1» — лучшая по dev на h22 среди попавших."""
    t16 = {"P": row(0, (0.30, 0.40, 0.55), (0.48, 0.74, 1.00)), "Q": row(1, (0.31, 0.41, 0.50), (0.60, 0.90, 0.90)), "S": row(2, (0.35, 0.45, 0.60), (0.46, 0.60, 0.80))}
    t_all = {**t16, "K3.S1": row(3, (0.50, 0.60, 0.20), (0.40, 0.90, 0.90))}
    return t16, t_all


def check_b(mod) -> None:
    t16, t_all = grid_b()
    s = mod.select(t16, t_all)
    assert s["single"] is None and s["A"] == []
    assert s["pic1"][1]["chosen"] == "P" and s["pic1"][5]["chosen"] == "P" and s["pic1"][22]["chosen"] == "K3.S1", "картины — по всем ступеням кругов 3 и 4"
    assert s["pic2"]["m"] == 2 and s["pic2"]["chosen"] == "P" and set(s["pic2"]["misses"]) == {22}
    t_all["Q"]["full"][22] = 1.10
    t_all["K3.S1"]["full"][22] = 1.20
    p = mod.select(t16, t_all)["pic1"][22]
    assert p["chosen"] is None and p["above"] == "P" and p["below"] == "S", "нет попавших: сверху — наименьшая выше коридора, снизу — наибольшая ниже"


def check_c(mod) -> None:
    for h, (lo, hi) in S.CORRIDOR.items():
        assert mod.in_corridor(h, lo) and mod.in_corridor(h, hi), "границы коридора включаются"
        assert not mod.in_corridor(h, lo - 1e-9) and not mod.in_corridor(h, hi + 1e-9)
    assert mod.in_corridor(5, 0.76) and mod.in_corridor(22, 0.94) and not mod.in_corridor(1, 0.45)


@pytest.mark.parametrize("check", [check_a, check_b, check_c], ids=["a", "b", "c"])
def test_rule_on_real_module(check):
    check(V)


MUT = [("выбор по full среди попавших", 'r = t[sid]["dev"][h] if h else r_key(t[sid]["dev"])', 'r = t[sid]["full"][h] if h else r_key(t[sid]["full"])', check_a),
       ("граница исключается", "return lo <= q <= hi", "return lo < q < hi", check_c),
       ("коридор только вниз", "return lo <= q <= hi", "return lo <= q <= TARGET[h]", check_c),
       ("картина 1: лучшая по full", "min(Ah, key=lambda i: _rank(t, i, h))", 'min(Ah, key=lambda i: t[i]["full"][h])', check_b),
       ("картины только по клеткам решётки", "t_all if t_all is not None else t16", "t16", check_b),
       ("A без допуска", 'adm = [i for i in t16 if t16[i]["adm"]]', "adm = list(t16)", check_a),
       ("ключ R — только h22", "return sum(dev[h] / TARGET[h] for h in H)", "return sum(dev[h] / TARGET[h] for h in H) * 0 - dev[22]", check_a)]


@pytest.mark.parametrize("title,old,new,check", MUT, ids=[m[0] for m in MUT])
def test_mutants(title, old, new, check):
    assert killed(check, load_mutant(VYB, old, new, "v4"))
