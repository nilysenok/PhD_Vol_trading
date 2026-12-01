"""R13-T2TAB: состав HAR-J серии UPR11 в таблице 2.5 строится по спецификации ступени; признак скачков виден; мутант «состав без J» ловится.

Тесты в сеть не ходят, боевые файлы не пишут.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.t1s4 import s4_spec  # noqa: E402
from models_v2.gl3v.t2tab import src, t_feat  # noqa: E402

CASES = (("UPR11.HJ1.R9", 5), ("UPR11.HJ5.C1", 3))


@pytest.fixture(scope="module", autouse=True)
def r13_only():
    if not (src.G / "UPR11/decisions_HJ5.json").is_file():
        pytest.skip("выпуск R13 ещё не заморожен")


@pytest.mark.parametrize(("sid", "n"), CASES)
def test_upr11_composition_has_jump_and_matches_n(sid, n):
    t = t_feat.upr11_composition(sid, n)
    assert t.startswith(f"{n} коэффициентов:") and "скачков" in t and "J0" in t and "HAR-J, а не HAR-RV" in t
    assert t_feat._composition({"model": "HAR-J", "n_inputs": float(n), "series_id": sid}, {}) == t


def test_wrong_n_is_not_invented():
    assert t_feat.upr11_composition("UPR11.HJ5.C1", 4) == ""
    assert t_feat._composition({"model": "HAR-J", "n_inputs": 4.0, "series_id": "UPR11.HJ5.C1"}, {}).startswith("нет источника")


@pytest.mark.parametrize(("sid", "n"), CASES)
def test_mutation_composition_without_jump_is_caught(sid, n, monkeypatch):
    real = s4_spec.spec_of_series_id
    monkeypatch.setattr(s4_spec, "spec_of_series_id", lambda s: (tuple(r for r in real(s)[0] if r != "J0"), real(s)[1]))
    t = t_feat.upr11_composition(sid, n)
    assert "J0" not in t and "скачков" not in t  # мутант виден: проверка выше на «скачков» и «J0» его роняет
    with pytest.raises(AssertionError):
        assert "скачков" in t and "J0" in t
