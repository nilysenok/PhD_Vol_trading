"""Р5-SIMPXGB: калибровка на собственном ряде (37; мутант «чужой ряд»), PIT калибровки, порядок аргументов (42), устойчивость (87, известный ответ)."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.kal import calc as kcalc, evalu
from models_v2.gl3v.stat import boot
from models_v2.gl3v.t2s2 import sel


def test_ni_passes_candidate_as_simple_and_base_as_exact(monkeypatch):
    got = {}
    monkeypatch.setattr(boot, "ni_upper", lambda a, b, h, w, B, **k: got.update(a=a, b=b, h=h, w=w, B=B) or {"accepted": True})
    sel.ni("CAND", "BASE", 5)
    assert got == {"a": "CAND", "b": "BASE", "h": 5, "w": "dev", "B": 2000}  # мутация «перепутаны направления» даёт a = BASE


def test_calibration_factor_ignores_rows_not_closed_by_d_and_mutation_tp_equals_date_changes_it():
    x = sel.raw_frames("B", 5)[0]
    c = sel.cell_of("B", 5)
    bad = x["date"] >= "2021-06-01"
    y = x.assign(rv=np.where(bad, x["rv"] * 5.0, x["rv"]))  # будущее (для d0) испорчено
    q = (x["date"] == x["date"][x["date"] <= "2021-06-03"].max()).to_numpy()
    for v in ("KL1", "KL3", "KL6"):
        assert np.array_equal(kcalc.calibrate(x, v, c)["c"].to_numpy()[q], kcalc.calibrate(y, v, c)["c"].to_numpy()[q]), v  # закрытые пары t⁺ ≤ d
    m = kcalc.calibrate(y.assign(tp=y["date"]), "KL1", c)["c"].to_numpy()[q]  # мутация: «закрыта» по дате, а не по t⁺
    assert not np.allclose(m, kcalc.calibrate(x, "KL1", c)["c"].to_numpy()[q], rtol=1e-6)


def test_calibration_is_taken_from_own_series_foreign_factor_is_worse(monkeypatch):
    """Мутант «калибровка с чужого ряда»: множитель базы поверх ряда кандидата. Ряд кандидата (здесь — база ×0,5) обязан получать свой множитель."""
    base = sel.raw_frames("B", 5)
    scaled = [d.assign(f=d["f"] * 0.5) for d in base]
    monkeypatch.setitem(sel._RAW, ("B", 5), scaled)
    own = sel.calibrated_tp("B", 5, "KL4")  # КЛ4 зависит от уровня ряда (КЛ1 — нет: множитель не меняется от f ×0,5)
    foreign_c = [kcalc.calibrate(d, "KL4", sel.cell_of("B", 5))["c"].to_numpy() for d in base]
    assert not np.allclose(own[0]["c"].to_numpy(), foreign_c[0], rtol=1e-3)  # свой множитель ≠ множитель чужого ряда
    foreign = [d.assign(f=d["f"] * c)[sel.KEYS] for d, c in zip(scaled, foreign_c)]
    r_own = evalu.check(evalu.pair_L(scaled, [d[sel.KEYS] for d in own]), 5, "dev")["rel_pct"]
    r_foreign = evalu.check(evalu.pair_L(scaled, foreign), 5, "dev")["rel_pct"]
    assert r_own > r_foreign + 3.0, (r_own, r_foreign)  # перенос чужого множителя уровень не лечит
    rows, pick = sel.rows_dev("B", 5)
    assert pick != "KL0" and {r["variant"]: r for r in rows}[pick]["rel_pct"] > 20.0
    sel.clear()


def _frames(f_factor):
    base = sel.raw_frames("B", 5)
    return [d.assign(f=d["rv"] * 1.5) for d in base], [d.assign(f=np.where(d["date"].dt.year == 2018, d["rv"] * 2.0, d["rv"] * f_factor)) for d in base]


def test_steadiness_known_answer_and_swap_mutation():
    """База f = 1,5·rv (QLIKE 0,0721); кандидат f = rv (0) везде, кроме 2018 (f = 2·rv, 0,193): хуже ровно в одном году, бумаг не хуже — все 17."""
    base, cand = _frames(1.0)
    assert sel.steadiness(cand, base, 5) == {"years_not_worse": 4, "tickers_not_worse": 17}
    assert sel.steadiness(base, cand, 5) != sel.steadiness(cand, base, 5)  # мутация «перепутаны кандидат и база» отличается
    assert sel.steadiness(base, base, 5) == {"years_not_worse": 5, "tickers_not_worse": 17}  # равенство — «не хуже»
