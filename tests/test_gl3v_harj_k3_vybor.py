"""HARJ-K3, T7: правило выбора (карточка круга 3, разд. 4.1; слова владельца ZHURNAL.md:120) — (а) несколько в коридоре: лучшая по dev, а не по full; (б) единой нет: картины 1 и 2; (в) границы коридора включаются.
Мутанты — копия модуля `k3_vybor` с одной подложенной правкой (в памяти) обязаны уронить проверку."""
from __future__ import annotations

import pytest

from models_v2.gl3v.harj_k3 import k3_spec as S, k3_vybor as V
from tests.test_gl3v_harj_k3_kit import PKG, killed, load_mutant

H = S.HORIZONS


def row(order: int, dev: tuple, full: tuple, adm: bool = True, param: int = 9) -> dict:
    return {"adm": adm, "dev": dict(zip(H, dev)), "full": dict(zip(H, full)), "param": param, "order": order}


def table_a() -> dict:
    """X и Y в коридоре на всех трёх; X лучше по dev, но дальше от цели на full; Z лучше по dev, но выше коридора на h5."""
    return {"X": row(0, (0.30, 0.40, 0.55), (0.47, 0.76, 0.93)), "Y": row(1, (0.31, 0.41, 0.56), (0.48, 0.74, 0.90)), "Z": row(2, (0.20, 0.30, 0.40), (0.48, 0.80, 0.90))}


def check_a(mod) -> None:
    s = mod.select(table_a())
    assert s["A"] == ["X", "Y"] and s["single"] == "X", "среди попавших берётся лучшая по dev (Z не попала на h5; Y ближе к цели на full)"


def table_b() -> dict:
    return {"P": row(0, (0.30, 0.40, 0.55), (0.48, 0.74, 1.00)), "Q": row(1, (0.31, 0.41, 0.50), (0.60, 0.90, 0.90)), "R": row(2, (0.20, 0.30, 0.40), (0.40, 0.90, 1.10)), "W": row(3, (0.1, 0.1, 0.1), (0.48, 0.74, 0.90), adm=False), "S": row(4, (0.35, 0.45, 0.60), (0.46, 0.60, 0.80))}


def check_b(mod) -> None:
    s = mod.select(table_b())
    assert s["single"] is None and s["A"] == []
    assert s["pic1"][1]["chosen"] == "P" and s["pic1"][5]["chosen"] == "P" and s["pic1"][22]["chosen"] == "Q"
    assert s["pic2"]["m"] == 2 and s["pic2"]["chosen"] == "P" and set(s["pic2"]["misses"]) == {22}
    t = table_b()
    t["Q"]["full"][22] = 1.10
    p = mod.select(t)["pic1"][22]
    assert p["chosen"] is None and p["above"] == "P" and p["below"] == "S", "нет попавших: сверху — наименьшая выше коридора (P 1,00 < Q, R 1,10), снизу — наибольшая ниже (S 0,80)"


def check_c(mod) -> None:
    for h, (lo, hi) in S.CORRIDOR.items():
        assert mod.in_corridor(h, lo) and mod.in_corridor(h, hi), "границы коридора включаются"
        assert not mod.in_corridor(h, lo - 1e-9) and not mod.in_corridor(h, hi + 1e-9)
    assert mod.in_corridor(1, 0.7 * S.TARGET[1] * 1.0) is False and mod.in_corridor(5, 0.78) is False, "коридор — по обе стороны цели"
    assert mod.in_corridor(5, 0.76) and mod.in_corridor(22, 0.94)  # выше цели, но в коридоре (старый коридор «только вниз» их бы не принял)


@pytest.mark.parametrize("check", [check_a, check_b, check_c], ids=["a", "b", "c"])
def test_t7_rule_on_real_module(check):
    check(V)


def test_corridor_is_5_percent_of_target():
    for h, t in S.TARGET.items():
        assert abs(S.CORRIDOR[h][0] - 0.95 * t) < 1e-12 and abs(S.CORRIDOR[h][1] - 1.05 * t) < 1e-12


VYB = f"{PKG}.k3_vybor"
MUT = [("выбор по full среди попавших", 'r = t[sid]["dev"][h] if h else r_key(t[sid]["dev"])', 'r = t[sid]["full"][h] if h else r_key(t[sid]["full"])', check_a),
       ("граница исключается", "return lo <= q <= hi", "return lo < q < hi", check_c),
       ("коридор только вниз", "return lo <= q <= hi", "return lo <= q <= S.TARGET[h]", check_c),
       ("картина 1: лучшая по full", 'min(Ah, key=lambda i: _rank(t, i, h))', 'min(Ah, key=lambda i: t[i]["full"][h])', check_b),
       ("картина 2: R без допуска", "adm = [i for i in t if t[i][\"adm\"]]", "adm = list(t)", check_b)]


@pytest.mark.parametrize("title,old,new,check", MUT, ids=[m[0] for m in MUT])
def test_t7_mutants(title, old, new, check):
    assert killed(check, load_mutant(VYB, old, new, "v"))
