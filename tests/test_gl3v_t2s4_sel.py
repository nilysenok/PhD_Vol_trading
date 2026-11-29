"""T2S4: калибровка на собственном ряде (37; мутант «чужой ряд»), PIT калибровки, порядок аргументов (42), устойчивость (87, известный ответ)."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.kal import calc as kcalc, evalu
from models_v2.gl3v.stat import boot
from models_v2.gl3v.t2s4 import chain, sel


def test_ni_passes_candidate_as_simple_and_base_as_exact(monkeypatch):
    got = {}
    monkeypatch.setattr(boot, "ni_upper", lambda a, b, h, w, B, **k: got.update(a=a, b=b, h=h, w=w, B=B) or {"accepted": True})
    sel.ni("CAND", "BASE", 22)
    assert got == {"a": "CAND", "b": "BASE", "h": 22, "w": "dev", "B": 2000}  # мутация «перепутаны направления» даёт a = BASE


def test_calibration_factor_ignores_rows_not_closed_by_d():
    x = chain.base_raw()[0]
    c = sel.cell_of("T2S2.K3", 22)
    y = x.assign(rv=np.where(x["date"] >= "2021-06-01", x["rv"] * 5.0, x["rv"]))
    q = (x["date"] == x["date"][x["date"] <= "2021-06-03"].max()).to_numpy()
    for v in ("KL1", "KL3", "KL6"):
        assert np.array_equal(kcalc.calibrate(x, v, c)["c"].to_numpy()[q], kcalc.calibrate(y, v, c)["c"].to_numpy()[q]), v
    m = kcalc.calibrate(y.assign(tp=y["date"]), "KL1", c)["c"].to_numpy()[q]  # мутация: «закрыта» по дате, а не по t⁺
    assert not np.allclose(m, kcalc.calibrate(x, "KL1", c)["c"].to_numpy()[q], rtol=1e-6)


def test_calibration_is_taken_from_own_series_foreign_factor_is_worse():
    """Мутант «калибровка с чужого ряда»: множитель базы поверх ряда кандидата. Кандидат здесь — база ×0,5 (уровень ошибочен), свой множитель его лечит."""
    base = chain.base_raw()
    scaled = [d.assign(f=d["f"] * 0.5) for d in base]
    own = sel.calibrated(scaled, "KL4", "cand", 22)
    foreign_c = [kcalc.calibrate(d, "KL4", sel.cell_of("base", 22))["c"].to_numpy() for d in base]
    assert not np.allclose(own[0]["c"].to_numpy(), foreign_c[0], rtol=1e-3)
    foreign = [d.assign(f=d["f"] * c)[sel.KEYS] for d, c in zip(scaled, foreign_c)]
    r_own = evalu.check(evalu.pair_L(scaled, [d[sel.KEYS] for d in own]), 22, "dev")["rel_pct"]
    r_foreign = evalu.check(evalu.pair_L(scaled, foreign), 22, "dev")["rel_pct"]
    assert r_own > r_foreign + 3.0, (r_own, r_foreign)
    rows, pick = sel.rows_dev(scaled, "cand", 22)
    assert pick != "KL0" and {r["variant"]: r for r in rows}[pick]["rel_pct"] > 20.0


def _frames():
    base = chain.base_raw()
    return [d.assign(f=d["rv"] * 1.5) for d in base], [d.assign(f=np.where(d["date"].dt.year == 2018, d["rv"] * 2.0, d["rv"])) for d in base]


def test_steadiness_known_answer_and_swap_mutation():
    """База f = 1,5·rv; кандидат f = rv, кроме 2018 (f = 2·rv, хуже): хуже ровно в одном году из 5, бумаг не хуже — 17."""
    base, cand = _frames()
    assert sel.steadiness(cand, base, 22) == {"years_not_worse": 4, "tickers_not_worse": 17}
    assert sel.steadiness(base, cand, 22) != sel.steadiness(cand, base, 22)
    assert sel.steadiness(base, base, 22) == {"years_not_worse": 5, "tickers_not_worse": 17}


def test_base_kl0_m17_dev_equals_recorded_value():
    """Известный ответ: М17 dev базы K3 + КЛ0 совпадает с `T2S2` (0,5358 по карточке)."""
    m = sel.m17_pair(chain.base_raw(), chain.base_fin(), 22, "dev")["M17"]
    assert abs(m - 0.5358) < 5e-4


def test_evaluate_identical_series_is_accepted_with_zero_loss():
    """Известный ответ: кандидат ≡ база (КЛ0) — потеря 0, принята; мутант «кандидат хуже» (f×0,5) не принимается."""
    raw = chain.base_raw()
    ok = sel.ni(chain.base_fin(), chain.base_fin(), 22)
    assert ok["loss_pct"] == 0.0 and ok["accepted"]
    bad = sel.ni([d.assign(f=d["f"] * 0.5)[sel.KEYS] for d in raw], chain.base_fin(), 22)
    assert bad["loss_pct"] > 0.5 and not bad["accepted"]
