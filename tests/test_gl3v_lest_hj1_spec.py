"""LEST HJ1: состав и порядок ступеней, допуск по условию HAR-J, меры сложности, пороги и ворота — против карточки `docs/plany/lestnicy/HJ1/LESTNICA.md` (разд. 1.3, «Критерий выбора»).
Мутанты: состав лестницы изменён после просмотра (м7); порядок не по мере (м1); ворота 1,00 × цель (м2); пороги — копия, а не чтение `upr8/spec.py`."""
from __future__ import annotations

import re

import pytest

from models_v2.gl3v.lest_hj1 import spec as S

# карточка, таблица 1.3: имя -> (компонент, параметров, оценок dev, оценок full, окно, допуск)
CARD = {"DJ": (2, 4, 12, 20, 1, False), "WJ": (2, 4, 12, 20, 5, False), "MJ": (2, 4, 12, 20, 22, False), "G80": (2, 4, 12, 20, S.INF_WINDOW, False), "G94": (2, 4, 12, 20, S.INF_WINDOW, False),
        "Dw1": (3, 4, 12, 20, 5, False), "Dm1": (3, 4, 12, 20, 22, False), "Wm1": (3, 4, 12, 20, 22, False), "DW": (3, 5, 15, 25, 5, False), "DM": (3, 5, 15, 25, 22, False),
        "WM": (3, 5, 15, 25, 22, False), "E2": (4, 4, 12, 20, 22, True), "K1E1": (4, 5, 15, 25, 22, True)}


def test_composition_equals_declared_ladder():
    """м7: набор и порядок ступеней = объявленному в карточке (ни одна не выброшена и не добавлена)."""
    assert [s.name for s in S.ALL] == list(CARD)
    assert [s.n for s in S.ALL] == list(range(1, 14))
    assert S.BASE.base and not any(s.base for s in S.STEPS)


@pytest.mark.parametrize("name", list(CARD))
def test_measures_equal_card_table(name):
    s, (comp, par, ed, ef, win, adm) = S.by_name(name), CARD[name]
    assert (s.components, s.params, s.estimates, s.window, s.admitted) == (comp, par, (ed, ef), win, adm)


def test_admitted_is_only_e2_below_base_and_eleven_excluded():
    assert [s.name for s in S.STEPS if s.admitted] == ["E2"]
    assert sum(not s.admitted for s in S.STEPS) == 11 and S.BASE.admitted


def test_admission_follows_composition_not_label():
    """EWMA — один ряд, окон нет; один общий наклон на d + w + m — компоненты есть (решение дирижёра, карточка 1.2)."""
    assert S.by_name("G80").flags == {"d": False, "w": False, "m": False, "J": True}
    assert S.by_name("E2").flags == {"d": True, "w": True, "m": True, "J": True}
    assert S.by_name("DM").flags == {"d": True, "w": False, "m": True, "J": True}


def _mutated_spec(old: str, new: str):
    import inspect
    import sys
    import types
    src = inspect.getsource(S)
    assert src.count(old) == 1
    mod = types.ModuleType(S.__name__ + "_mut")
    mod.__package__, mod.__file__ = S.__package__, S.__file__
    sys.modules[mod.__name__] = mod  # dataclass разрешает аннотации через sys.modules
    try:
        exec(compile(src.replace(old, new), S.__file__, "exec"), mod.__dict__)
    finally:
        sys.modules.pop(mod.__name__, None)
    return mod


@pytest.mark.parametrize("new", ['self.flags["d"] and self.flags["w"]', 'self.flags["d"] and self.flags["w"] and self.flags["J"]', 'self.flags["w"] and self.flags["m"] and self.flags["J"]', "True"])
def test_mutant_admission_rule_is_caught(new):
    """Допуск ослаблен (нет m / нет d / нет проверки) — множество допущенных перестаёт быть {E2} и опоры K1E1."""
    m = _mutated_spec("return all(self.flags.values())", f"return {new}")
    assert [s.name for s in m.STEPS if s.admitted] != ["E2"]


def test_order_key_does_not_decrease_along_ladder():
    """м1: порядок по мере (компонент → параметров → оценок → окно), а не по М17 и не по full."""
    keys = [s.order_key for s in S.ALL]
    assert keys == sorted(keys)


def test_order_key_mutant_unordered_is_detected():
    swapped = [S.STEPS[1], S.STEPS[0]] + list(S.STEPS[2:])
    keys = [s.order_key for s in swapped]
    assert keys != sorted(keys)  # DJ (окно 1) и WJ (окно 5) в обратном порядке — проверка порядка ловит


def test_ids_registered_equal_card_ids():
    ids = {s.id for s in S.STEPS}
    assert ids == {f"UPR12.HJ1.{n}" for n in ("DJ", "WJ", "MJ", "G80", "G94", "Dw1", "Dm1", "Wm1", "DW", "DM", "WM", "E2")} and len(ids) == 12
    assert S.BASE.id == "T1S5.h1.Z.K1E1"


def test_thresholds_read_from_upr8_spec_match_card():
    t = S.thresholds()
    assert (t["lim_pct"], t["min_tickers"], t["min_years"], t["crisis"], t["crisis_name"]) == (1.0, 14, 4, ("2020-02-01", "2020-04-30"), "2020-02…04")
    text = S.CARD.read_text(encoding="utf-8")
    for needle in ("`LIM_PCT = 1.0`", "`MIN_TICKERS, MIN_YEARS = 14, 4`", "0,4656", "не больше 1,0 %"):
        assert needle in text


def test_thresholds_are_read_not_copied(tmp_path):
    p = tmp_path / "spec.py"
    p.write_text(S.U8_SPEC.read_text(encoding="utf-8").replace("LIM_PCT = 1.0", "LIM_PCT = 1.5").replace("MIN_TICKERS, MIN_YEARS = 14, 4", "MIN_TICKERS, MIN_YEARS = 13, 3"), encoding="utf-8")
    t = S.thresholds(p)
    assert (t["lim_pct"], t["min_tickers"], t["min_years"]) == (1.5, 13, 3)


def test_target_and_gate_boundary():
    assert S.target() == 0.48
    g = S.gate()
    assert g == 0.4656 and 0.4656 <= g and not 0.4657 <= g
    assert S.gate(0.48) != round(1.00 * 0.48, 10)  # м2: ворота 0,97 × цель, а не 1,00 × цель


def test_series_name_carries_window_and_ids_have_no_collision():
    assert re.fullmatch(r"LEST\.HJ1\.E2\.(dev|full)\.parquet", S.series_path("E2", "dev").name)
    assert S.series_path("E2", "dev") != S.series_path("E2", "full")


def test_code_sha_covers_calc_files_and_changes_with_params():
    a = S.params_sha(S.by_name("E2"))
    assert a != S.params_sha(S.by_name("DW")) and len(S.code_sha()) == 64
