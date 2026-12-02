"""R13-OTD: версии UPR11 и прежние версии вне SLOZHNOST_V2 берутся из источников серии; мутант «не найдена / подставлена прежняя» ловится.

Тесты в сеть не ходят, боевые файлы не пишут.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.otd import harj  # noqa: E402
from models_v2.gl3v.otd.src import P, OtdError, Src  # noqa: E402

G = ROOT / P


@pytest.fixture(scope="module", autouse=True)
def r13_only():
    if not (G / "UPR11/decisions_HJ5.json").is_file() or not (G / "FIX/FIX_h5.json").is_file():
        pytest.skip("выпуск R13 ещё не заморожен")


def _rows(doc):
    return {(r[0], r[1]): r for r in doc.sections[0].rows}


def test_upr11_rows_come_from_series_sources():
    rows = _rows(harj.build(Src(ROOT)))
    steps = harj.upr11_steps(Src(ROOT))
    for sid, h in (("UPR11.HJ1.R9", "1"), ("UPR11.HJ5.S1", "5")):  # R14: простая h5 — S1; C1 — extra (Ж-332), см. тест ниже
        r = rows[(sid, h)]
        assert r[4] == "да"
        assert steps[sid]["cfg"]["jump"] is True
        assert r[-1].count("SLOZHNOST_V2.csv") == 1


def test_prior_versions_outside_v2_take_params_from_manifest():
    rows = _rows(harj.build(Src(ROOT)))
    assert rows[("T1S4.h5.Cjfe", "5")][5:7] == ["4", "21"]
    assert rows[("T1-FULL-FINAL", "5")][5:7] == ["8", "25"]
    assert rows[("T1-FULL-FINAL", "22")][5:7] == ["8", "25"]


def test_mutation_upr11_version_not_found_is_refused(monkeypatch):
    real = harj.upr11_steps

    def lost(src):
        d = real(src)
        d.pop("UPR11.HJ5.S1")
        return d
    monkeypatch.setattr(harj, "upr11_steps", lost)
    with pytest.raises(OtdError, match="UPR11.HJ5.S1"):
        harj.build(Src(ROOT))


def test_mutation_prior_version_substituted_is_caught(monkeypatch):
    """Подмена прежнего решения (параметры из чужой версии) расходится с входами манифеста: отказ, не молчаливая подстановка."""
    src = Src(ROOT)
    v2 = src.csv(harj.V2)
    dec = (src.json(harj.S5_DEC), src.json(harj.S7_DEC), src.json(harj.C10_DEC), 1, lambda: {}, src.json(harj.S4_DEC))
    with pytest.raises(OtdError):
        harj._fp("T1-FULL-FINAL", 5, v2, dec, 24)  # входов манифеста 24 ≠ 25 строки V2 на другом горизонте
    with pytest.raises(OtdError):
        harj._fp("T1S4.h5.NoSuch", 5, v2, dec, 21)
    with pytest.raises(OtdError):
        harj._fp("T1S4.h5.Cjfe", 5, v2, dec[:5])  # без манифеста прежнее значение не подставляется
