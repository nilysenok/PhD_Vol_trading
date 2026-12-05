"""xgbtik st22 (круг 7, лист Л8): правило круга 7 кодом — планки, допуск, выбор по горизонту. Известные ответы — числа карточки (запись X-021); мутанты — копии `st22_pravilo.py`."""
from __future__ import annotations

import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import st22_pravilo as R

GOALS = {("full", 5): 0.930, ("full", 22): 1.100, ("test2019", 5): 0.385, ("test2019", 22): 0.459}


@pytest.mark.parametrize("h, full, want", [
    (5, 0.6968, "4 %"), (5, 0.6969, "3 %"), (5, 0.7040, "3 %"), (5, 0.7041, "1 %"), (5, 0.7185, "1 %"), (5, 0.7186, "нет"), (5, 0.6000, "4 %"),
    (22, 0.8494, "4 %"), (22, 0.8495, "3 %"), (22, 0.8583, "3 %"), (22, 0.8584, "1 %"), (22, 0.8760, "1 %"), (22, 0.8761, "нет")])
def test_planka_on_card_boundaries(h, full, want):
    assert R.planka(h, full) == want


def test_planki_follow_from_harj_by_one_three_four_percent():
    """Числа карточки = HAR-J · (1 − доля) с округлением до четырёх знаков (проверка самих констант)."""
    for h in R.HS:
        for (bound, name), share in zip(reversed(R.PLANKI[h]), (0.01, 0.03, 0.04)):
            assert name == f"{round(share * 100)} %" and abs(bound - R.HARJ[h] * (1 - share)) < 6e-5


def test_otnoshenie_known_answer():
    assert R.otnoshenie_pct(5, 0.7258) == pytest.approx(100.0) and R.otnoshenie_pct(22, 0.8848 * 0.97) == pytest.approx(97.0)


@pytest.mark.parametrize("h, full, t19, ok, part", [
    (5, 0.70, 0.3741, True, ""), (5, 0.70, 0.3742, False, "2019"), (5, 0.9301, 0.30, False, "full"), (5, 0.93, 0.30, True, ""),
    (22, 0.86, 0.4555, True, ""), (22, 0.86, 0.4556, False, "2019"), (22, 1.1001, 0.40, False, "full"), (22, 1.10, 0.40, True, "")])
def test_dopusk_boundaries_and_reason(h, full, t19, ok, part):
    got, why = R.dopusk(h, full, t19, GOALS)
    assert got is ok and (part in why if part else why == "")


def row(st, f, h, dev, ok=True, ref=False):
    return {"stupen": st, "forma": f, "h": h, "dev": dev, "dopusk": ok, "spravka": ref}


ROWS = [row("A", "exp", 5, 0.40), row("B", "T2c30", 5, 0.30, ok=False), row("C_0", "exp", 5, 0.20, ref=True), row("D", "T2p", 5, 0.35), row("E", "exp", 5, 0.35),
        row("A", "exp", 22, 0.60, ok=False), row("B", "T2c30", 22, 0.70, ok=False)]


def test_choose_known_answer_excludes_refused_and_reference_ties_by_name():
    got = R.choose(ROWS)
    assert (got[5]["stupen"], got[5]["forma"]) == ("D", "T2p")  # B (лучше по dev) не допущена, C_0 — справка; D и E равны по dev — по имени
    assert got[22] is None  # допущенных нет — «нет», а не ближайшая


def test_choose_is_per_horizon():
    rows = ROWS + [row("Z", "exp", 22, 0.9)]
    assert R.choose(rows)[22]["stupen"] == "Z" and R.choose(rows)[5]["stupen"] == "D"


@pytest.mark.parametrize("fname, old, new, check", [
    ("st22_pravilo.py", "return next((name for bound, name in PLANKI[h] if le(full, bound)), \"нет\")", "return next((name for bound, name in reversed(PLANKI[h]) if le(full, bound)), \"нет\")",
     lambda m: m.planka(5, 0.60) == "4 %"),
    ("st22_pravilo.py", "if not le(t19, T19_MAX[h]):", "if False:", lambda m: not m.dopusk(5, 0.70, 0.380, GOALS)[0]),  # 0,380 — в прежней цели 0,385, но хуже нынешнего 0,3741
    ("st22_pravilo.py", "key=lambda r: (r[\"dev\"], r[\"stupen\"], r[\"forma\"])) if ok", "key=lambda r: (-r[\"dev\"], r[\"stupen\"], r[\"forma\"])) if ok", lambda m: m.choose(ROWS)[5]["stupen"] == "D"),
    ("st22_pravilo.py", "r[\"dopusk\"] and not r[\"spravka\"]]", "r[\"dopusk\"]]", lambda m: m.choose(ROWS)[5]["stupen"] == "D"),
])
def test_mutants_are_caught(tmp_path, fname, old, new, check):
    pkg = H.mutant(tmp_path, fname, old, new)
    assert check(H.mod(pkg, "st22_pravilo")) is False  # мутант даёт неверный ответ …
    assert check(R) is True  # … настоящий модуль — верный
