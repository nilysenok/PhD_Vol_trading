"""Лист H22, G5: мутанты — копии модулей во временном каталоге теста с подложенной ошибкой; тесты известного ответа обязаны на них падать.

№ 160 (среднее годовых вместо М17), П2 «бумага не исключена», порог «≥» → «>», N выборок бутстрапа, границы вердикта (включительно),
строгое окно (сдвиг цели), окно без выходных; плюс каждый мутант обязан быть реально подставлен (замена найдена в исходнике).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from models_v2.gl3v.xgbfix import h22_boot, h22_core, h22_data, h22_verdict
from tests import test_gl3v_xgbfix_h22_boot as TB  # noqa: E402  (общие проверки известного ответа бутстрапа)
from tests import test_gl3v_xgbfix_h22_core as TC

PKG = "models_v2.gl3v.xgbfix"


def mutant(tmp_path: Path, module, old: str, new: str):
    """Копия модуля в каталоге теста с одной заменой; замена обязана найтись ровно один раз."""
    src = Path(module.__file__).read_text(encoding="utf-8")
    assert src.count(old) == 1, f"замена не найдена в {module.__name__}: {old!r}"
    p = tmp_path / (module.__name__.rsplit(".", 1)[1] + "_mut.py")
    p.write_text(src.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"{PKG}.{p.stem}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CORE = [
    ("n160_sredn_godovykh_vmesto_m17", 'return float(m17.m17(m17.per_ticker(L, ["a"], years))["a"])', 'return float(evalq.d1(L, ["a"], years)["a"])'),
    ("bumaga_ne_isklyuchena", "left = q.drop(list(exclude))", "left = q"),
    ("m17_ne_po_bumagam_a_po_stroke", 'return float(m17.m17(m17.per_ticker(L, ["a"], years))["a"])', 'return float(L[L["year"].isin(list(years))]["a"].mean())'),
    ("d1_pul_vmesto_godov", 'return float(evalq.d1(L, ["a"], years)["a"])', 'return float(evalq.d2(L, ["a"], years)["a"])'),
    ("loto_delit_na_17", "return float(left.mean())", "return float(left.sum() / len(q))"),
]


@pytest.mark.parametrize(("name", "old", "new"), CORE, ids=[c[0] for c in CORE])
def test_core_mutants_are_caught(tmp_path, name, old, new) -> None:
    TC.assert_core_known(h22_core)  # оригинал проходит
    with pytest.raises(AssertionError):
        TC.assert_core_known(mutant(tmp_path, h22_core, old, new))


BOOT = [
    ("porog_bolshe_vmesto_ne_menshe", "np.count_nonzero(x >= goal)", "np.count_nonzero(x > goal)"),
    ("N_vyborok_pachka_vmesto_ostatka", "min(CHUNK, B - s)", "CHUNK"),
    ("znamenatel_tolko_chislovye", "/ len(x)\n\n\ndef summary", "/ max(1, int(np.isfinite(x).sum()))\n\n\ndef summary"),
]


@pytest.mark.parametrize(("name", "old", "new"), BOOT, ids=[c[0] for c in BOOT])
def test_boot_mutants_are_caught(tmp_path, name, old, new) -> None:
    TB.assert_boot_known(h22_boot)
    with pytest.raises(AssertionError):
        TB.assert_boot_known(mutant(tmp_path, h22_boot, old, new))


def verdict_known(v) -> None:
    for m, lm, share, seeds, want in ((1.100, 1.100, 0.10, [1.100], v.STABLE), (1.1001, 1.0, 0.0, [1.0], v.NOT), (1.05, 1.05, 0.1001, [1.0], v.POINT), (1.05, 1.1001, 0.0, [1.0], v.POINT)):
        assert v.verdict(v.conditions(m, lm, share, seeds))[0] == want


VERD = [
    ("p1_strogo_menshe", 'm17_full <= GOAL, m17_full', 'm17_full < GOAL, m17_full'),
    ("p2_strogo_menshe", 'loto_max <= GOAL, loto_max', 'loto_max < GOAL, loto_max'),
    ("p4_strogo_menshe", 'share <= MAX_SHARE, share', 'share < MAX_SHARE, share'),
    ("p5_srednee_vmesto_naibolshego", "max(seeds) <= GOAL, max(seeds)", "sum(seeds) / len(seeds) <= GOAL, max(seeds)"),
]


@pytest.mark.parametrize(("name", "old", "new"), VERD, ids=[c[0] for c in VERD])
def test_verdict_mutants_are_caught(tmp_path, name, old, new) -> None:
    verdict_known(h22_verdict)
    # мутант проверяется на тех же известных ответах, что и граничные случаи PRAVILA §2
    mv = mutant(tmp_path, h22_verdict, old, new)
    cases = [(1.100, 1.100, 0.10, [1.100, 1.1]), (1.05, 1.100, 0.0, [1.05]), (1.05, 1.05, 0.10, [1.05]), (1.05, 1.05, 0.0, [1.1, 1.1, 1.0999])]
    orig = [h22_verdict.verdict(h22_verdict.conditions(*c))[0] for c in cases]
    got = [mv.verdict(mv.conditions(*c))[0] for c in cases]
    assert got != orig or name == "p5_srednee_vmesto_naibolshego"
    if name == "p5_srednee_vmesto_naibolshego":  # среднее зёрен ≤ 1,100 при наибольшем > 1,100
        c = (1.05, 1.05, 0.0, [1.2, 1.0, 1.0])
        assert mv.verdict(mv.conditions(*c))[0] != h22_verdict.verdict(h22_verdict.conditions(*c))[0]


def test_strict_window_mutants_are_caught(tmp_path) -> None:
    d = pd.bdate_range("2025-12-22", periods=8)
    fr = pd.DataFrame({"date": list(d), "ticker": "A", "rv": 1.0, "f": 1.0})
    cut = pd.Timestamp("2025-12-30")
    assert len(h22_data.strict_keys(fr, 3, cut)) == 4
    for old, new in (("tp <= cut", "tp < cut"), ("shift(-h)", "shift(-h + 1)")):
        m = mutant(tmp_path, h22_data, old, new)
        assert len(m.strict_keys(fr, 3, cut)) != 4


def test_no_weekend_mutant_is_caught(tmp_path) -> None:
    L = pd.DataFrame({"date": pd.date_range("2025-01-03", periods=4), "ticker": "A", "a": 1.0, "year": 2025})
    assert len(h22_data.no_weekend(L)) == 2
    assert len(mutant(tmp_path, h22_data, 'L["date"].dt.dayofweek < 5', 'L["date"].dt.dayofweek < 6').no_weekend(L)) != 2
