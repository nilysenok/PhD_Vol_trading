"""HARJ-CENTR: `--period-b` на синтетике (панель до 03.02.2026, настоящих данных нет). Число периода 2017 — 03.02.2026 = среднее по 17 бумагам QLIKE строк 2017–2025 и якоря 2026; число января–февраля 2026 — только строки 2026; контроль: М17 2017–2025 на этой панели равно записанному в реестре
(иначе отказ); клетка, не посчитанная в круге, — отказ; клетки разных кругов — отказ. Мутанты: период без 2026; контроль записанного снят; в число января–февраля попадают все годы."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_centr import ct_dvizhok as CD, ct_period as PB, ct_reestr as RE, ct_spec as S
from models_v2.gl3v.harj_pod import pd_metr as PM
from tests.test_gl3v_harj_centr_kit import killed_assert, load_mutant, make_circle, must_raise, synth

PM_ = "models_v2.gl3v.harj_centr.ct_period"


@pytest.fixture(scope="module")
def panel():
    return synth(0.5, (1, 2), end="2026-02-03")


def qlike17(fr: pd.DataFrame) -> float:
    """Независимо от `pd_metr`: среднее по бумагам среднего QLIKE (r − ln r − 1, r = rv / f) по строкам rv > 0."""
    d = fr[fr["rv"] > 0]
    r = d["rv"] / d["f"]
    return float((r - np.log(r) - 1.0).groupby(d["ticker"]).mean().mean())


def prepare(monkeypatch, tmp_path, panel, wrong: bool = False):
    cells, d = make_circle(monkeypatch, tmp_path)
    c = cells[0]
    monkeypatch.setattr(PB.O, "read_panel", lambda: panel)
    RE.register(12, cells, "c", "k")
    for h in S.HORIZONS:
        a, _ = CD.forecast(panel, c, h, "full")
        RE.record(12, c.id, h, "full", PM.m17_window(a, "full") * (1.01 if wrong else 1.0), "s", 1)
    return cells, d


def check_numbers(PBm, tmp_path, monkeypatch, panel) -> None:
    cells, d = prepare(monkeypatch, tmp_path, panel)
    c = cells[0]
    out = PBm.cmd_period_b([c.id])
    f = pd.read_csv(d / "PERIOD_B.csv")
    assert len(out) == 3 and f["h"].tolist() == [1, 5, 22]
    for _, r in f.iterrows():
        a, _ = CD.forecast(panel, c, int(r["h"]), "full")
        y, _ = CD.forecast(panel, c, int(r["h"]), "full", years=(2026,))
        y = y[pd.to_datetime(y["date"]).dt.year == 2026]
        assert r["strok_2026"] == len(y) and len(y) > 0 and not (pd.to_datetime(y["tp"]) > S.LIMIT).any()
        want_b = qlike17(pd.concat([a, y], ignore_index=True))
        want_26 = qlike17(y)
        assert r["m17_2017_03022026"] == pytest.approx(want_b, rel=1e-9) and r["m17_yanvar_fevral_2026"] == pytest.approx(want_26, rel=1e-9)
        assert abs(want_b - qlike17(a)) > 1e-9 and abs(want_26 - qlike17(a)) > 1e-9  # 2026 вошёл в число и не совпал с 2017–2025


def test_period_b_numbers_independent(tmp_path, monkeypatch, panel):
    check_numbers(PB, tmp_path, monkeypatch, panel)


def test_period_b_repeat_replaces_rows(tmp_path, monkeypatch, panel):
    cells, d = prepare(monkeypatch, tmp_path, panel)
    PB.cmd_period_b([cells[0].id])
    PB.cmd_period_b([cells[0].id])
    assert len(pd.read_csv(d / "PERIOD_B.csv")) == 3


def test_refused_when_registered_number_differs(tmp_path, monkeypatch, panel):
    cells, _ = prepare(monkeypatch, tmp_path, panel, wrong=True)
    must_raise(SystemExit, PB.cmd_period_b, [cells[0].id])


def test_refused_when_cell_not_counted(tmp_path, monkeypatch, panel):
    cells, _ = make_circle(monkeypatch, tmp_path)
    monkeypatch.setattr(PB.O, "read_panel", lambda: panel)
    RE.register(12, cells, "c", "k")
    must_raise(SystemExit, PB.cmd_period_b, [cells[0].id])
    must_raise(SystemExit, PB.cmd_period_b, ["K12.L9999.J0.W66.U100"])  # клетки нет в KLETKI.csv
    must_raise(SystemExit, PB.cmd_period_b, [cells[0].id, "K13.L5000.J0.W66.U100"])  # разные круги


def test_mutant_years_without_2026_caught(tmp_path, monkeypatch, panel):
    m = load_mutant(PM_, "YEARS_B = tuple(range(2017, 2027))", "YEARS_B = tuple(range(2017, 2026))", "y25")
    assert killed_assert(check_numbers, m, tmp_path, monkeypatch, panel)


def test_mutant_registered_check_removed_caught(tmp_path, monkeypatch, panel):
    m = load_mutant(PM_, "if abs(PM.m17_window(a, \"full\") - float(got[\"value\"])) > 1e-12:", "if False:", "nochk")
    cells, _ = prepare(monkeypatch, tmp_path, panel, wrong=True)
    must_raise(SystemExit, PB.cmd_period_b, [cells[0].id])
    assert killed_assert(must_raise, SystemExit, m.cmd_period_b, [cells[0].id])


def test_mutant_jan_feb_all_years_caught(tmp_path, monkeypatch, panel):
    m = load_mutant(PM_, '"m17_yanvar_fevral_2026": PM.m17_years(y, [S.K.YEAR_2026])', '"m17_yanvar_fevral_2026": PM.m17_years(both, YEARS_B)', "alljan")
    assert killed_assert(check_numbers, m, tmp_path, monkeypatch, panel)
