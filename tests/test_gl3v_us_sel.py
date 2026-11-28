"""Р4-T23S: калибровка на собственном ряде (PIT, 37), порядок аргументов (42), выравнивание рядов, порядок цепочки (с мутациями)."""
from __future__ import annotations

import numpy as np
import pytest

from models_v2.gl3v.kal import calc as kcalc
from models_v2.gl3v.stat import boot
from models_v2.gl3v.us import chain, run, sel, spec as S


def test_ni_passes_candidate_as_simple_and_previous_as_exact(monkeypatch):
    got = {}
    monkeypatch.setattr(boot, "ni_upper", lambda a, b, h, w, B, **k: got.update(a=a, b=b, h=h, w=w, B=B) or {"accepted": True})
    sel.ni("CAND", "BASE")
    assert got == {"a": "CAND", "b": "BASE", "h": 5, "w": "dev", "B": 2000}  # мутация «перепутаны направления» даёт a = BASE


def test_calibration_factor_ignores_rows_not_closed_by_d_and_mutation_tp_equals_date_changes_it():
    x = sel.raw_frames("L1")[0]
    c = sel.cell_of("L1")
    d0 = np.datetime64("2021-06-03")
    bad = x["date"] >= "2021-06-01"
    y = x.assign(rv=np.where(bad, x["rv"] * 5.0, x["rv"]))  # будущее (для d0) испорчено
    q = (x["date"] == x["date"][x["date"] <= "2021-06-03"].max()).to_numpy()
    for v in ("KL1", "KL3", "KL6"):
        a = kcalc.calibrate(x, v, c)["c"].to_numpy()[q]
        b = kcalc.calibrate(y, v, c)["c"].to_numpy()[q]
        assert np.array_equal(a, b), v  # закрытые пары t⁺ ≤ d: испорченные строки не входят
    m = kcalc.calibrate(y.assign(tp=y["date"]), "KL1", c)["c"].to_numpy()[q]  # мутация: «закрыта» по дате, а не по t⁺
    assert not np.allclose(m, kcalc.calibrate(x, "KL1", c)["c"].to_numpy()[q], rtol=1e-6) and d0


def test_selection_is_on_own_series_scaled_series_gets_its_own_level_variant(monkeypatch):
    x = sel.raw_frames("L1")
    monkeypatch.setitem(sel._RAW, "L1", [d.assign(f=d["f"] * 0.5) for d in x])
    rows, pick = sel.rows_dev("L1")
    got = {r["variant"]: r for r in rows}
    assert pick not in ("KL0", "KL1") and got[pick]["rel_pct"] > 20.0  # перенос КЛ1 от U5 уровень не лечит; выбор — по собственному ряду


def test_verify_raw_catches_shifted_series(monkeypatch):
    chain.verify_raw("L1")
    x = sel.raw_frames("L1")
    import pandas as pd
    monkeypatch.setitem(sel._RAW, "L1", [d.assign(date=d["date"] + pd.Timedelta(days=1)) for d in x])  # мутация: ряд сдвинут на +1 день
    with pytest.raises(ValueError):
        chain.verify_raw("L1")


def test_next_candidate_refused_until_previous_accepted(monkeypatch):
    st = [{"id": "L1", "state": "принята"}, {"id": "L2", "state": "не принята"}]
    monkeypatch.setattr(chain, "status", lambda fam: st)
    with pytest.raises(SystemExit):
        run._allowed("L3")
    st[1]["state"] = "принята"
    run._allowed("L3")
    run._allowed("L1")  # первый в цепочке — без условий


def test_chain_constants_declared_in_card():
    assert S.CHAIN["XGB"] == ("X1", "X2", "X3", "X4") and S.CHAIN["LGB"][:3] == ("L1", "L2", "L3")
    assert S.CAND["X1"][2] == (50, 6) and S.CAND["X2"][2] == (50, 3) and S.CAND["X3"][2] == (50, 2) and S.CAND["X4"][2] == (50, 1)
    assert [S.CAND[k][2] for k in ("L1", "L2", "L3")] == [2, 4, 8]
