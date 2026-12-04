"""G4: показатели устойчивости ранга (m_ustojchivost) по известному ответу."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import m_ustojchivost as U  # noqa: E402


def test_m_ustojchivost_odinakovye_ryady_dayut_edinicu():
    sp = np.random.default_rng(1).normal(size=500)
    r = U._sravnit(sp, sp.copy())
    assert r["spirmen"] == pytest.approx(1.0) and r["sovpadenie_desyatok"] == 1.0
    assert r["mesto_luchshej_goda_v_proshlom"] == pytest.approx(1 / 500) and r["mesto_vybrannoj_po_proshlomu_v_godu"] == pytest.approx(1 / 500)


def test_m_ustojchivost_obratnyj_ryad_dayut_minus_edinicu_i_nol_desyatok():
    sp = np.arange(500, dtype=float)
    r = U._sravnit(sp, -sp)
    assert r["spirmen"] == pytest.approx(-1.0) and r["sovpadenie_desyatok"] == 0.0
    assert r["mesto_luchshej_goda_v_proshlom"] == 1.0  # лучшая года — худшая в прошлом: последнее место, доля 1


def test_m_ustojchivost_chastichnoe_sovpadenie_desyatok_i_nichya_po_nomeru():
    sp = np.zeros(100)
    sy = np.zeros(100)
    sp[:7] = 1.0  # лучшие в прошлом: 0..6, остальные — ничья на 0
    sy[4:14] = 1.0  # лучшие в году: 4..13
    r = U._sravnit(sp, sy)
    # десятка прошлого: 0..6 и ничья по номеру 7, 8, 9; десятка года: 4..13; общие 4..9
    assert r["sovpadenie_desyatok"] == 0.6
    assert U._top(np.zeros(5), 2) == {0, 1}  # ничья — меньший номер конфигурации


def test_m_ustojchivost_chislo_sdelok_porogi():
    vh = np.array([0, 4, 5, 9, 10, 19, 20, 100], dtype=float)
    r = U._sdelki(vh, "okno")
    assert (r["okno_konf_menshe_5"], r["okno_konf_menshe_10"], r["okno_konf_menshe_20"], r["okno_max"]) == (2, 4, 6, 100.0)
