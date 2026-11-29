"""Р5-C7R: единица h цикла 7 (`t4c7/run_unit.py`) — правило принятия ARH7 6.2, ворота, F ≡ B0 при непринятии, к2 и абляции, записи реестра. Ряды подаются подменой `lnf` (проходы — в тестах walk)."""
from __future__ import annotations

import numpy as np
import pytest

import t4c7_r_synth as SY
from models_v2.gl3v.t4c7 import ladder as LD, perm as PM, run_unit as RU

H1 = 1


@pytest.fixture(scope="module")
def c1():
    return SY.ctx(1, n=900, nt=17)


def toward(c, share):
    """ln F⁰ + share·(ln y − ln F⁰): ряд, «лучше входа» на долю share (подсмотр y — только для логики лестницы)."""
    return c["f0"] + share * (np.log(c["key"]["y"].to_numpy()) - c["f0"])


def fake(c, table, calls=None):
    def lnf(ctx, key, name, rec, seed=None, work=None):
        if calls is not None:
            calls.append((key, name, rec, seed))
        v = table[name] if name in table else (table["C2k"] if key.startswith("C2k") else table.get("abl", c["f0"]))
        return v, []
    return lnf


def table(c, **kw):
    f0 = c["f0"]
    t = {"ANC": toward(c, 0.1), "LIN": toward(c, 0.3), "LINk": f0 + 0.0, "GBM": toward(c, 0.3), "GBMp": f0 + 0.0, "D1H": toward(c, 0.1), "GBM.nr": toward(c, 0.3), "C2k": f0, "abl": toward(c, 0.1)}
    t.update(kw)
    return t


def run(c, monkeypatch, tab, calls=None, extras=False):
    monkeypatch.setattr(RU, "lnf", fake(c, tab, calls))
    return RU.compute(c, None, strict=True, with_extras=extras)


def test_gbm_that_only_equals_lin_is_not_accepted_lin_is(c1, monkeypatch):
    u = run(c1, monkeypatch, table(c1))
    r = {x["name"]: x for x in u["rows"]}
    assert u["chain"] == ["LIN"] and not r["GBM"]["pass"] and r["GBM"]["f_ctl"] is False and r["LIN"]["pass"] and r["ANC"]["pass"]


def test_gbm_better_than_lin_anc_linK_gbmp_is_accepted(c1, monkeypatch):
    u = run(c1, monkeypatch, table(c1, GBM=toward(c1, 0.5)))
    assert u["chain"] == ["GBM"] and u["rows"][0]["pass"] and u["accepted"] and u["gate"]["pass"]


def test_control_identical_to_step_blocks_step_and_anc_follows(c1, monkeypatch):
    u = run(c1, monkeypatch, table(c1, LINk=toward(c1, 0.3), GBM=toward(c1, 0.1)))
    r = {x["name"]: x for x in u["rows"]}
    assert r["LIN"]["ctl_identical"] == ["LINk"] and not r["LIN"]["pass"] and u["chain"] == ["ANC"]       # контроль сохраняет механизм (№ 218 (е))


def test_nothing_accepted_gives_F_equal_B0_no_gate_no_grid_no_extras(c1, monkeypatch):
    f0 = c1["f0"]
    u = run(c1, monkeypatch, table(c1, ANC=f0 + 0.001, LIN=f0 + 0.001, GBM=f0 + 0.001), extras=True)
    assert u["chain"] == [] and not u["accepted"] and u["gate"] is None and u["grid"] == [] and u["c2"] is None and u["abl"] == []
    assert np.array_equal(u["series"]["F"], c1["b0"]) and np.array_equal(u["series"]["F_c7"], c1["b0"])


def test_gate_failed_step_stays_reference_F_is_B0(c1, monkeypatch):
    tab = table(c1, GBM=toward(c1, 0.3), LIN=toward(c1, 0.25), ANC=toward(c1, 0.1))
    c = dict(c1, b0=toward(c1, 0.6))                                                                        # B0 заведомо лучше ступени
    u = run(c, monkeypatch, tab, extras=True)
    assert u["chain"] and not u["gate"]["pass"] and not u["accepted"] and np.array_equal(u["series"]["F"], c["b0"])
    assert np.array_equal(u["series"]["F_c7"], tab[u["chain"][0]]) and len(u["grid"]) == 4 and u["c2"] is None and u["abl"] == []


def test_gate_applies_on_h1_and_h22_not_on_h5():
    assert LD.GATE == {1: "B0", 5: None, 22: "B0"}
    c5 = SY.ctx(5, n=700)
    g = RU.gate(c5, {"LIN": toward(c5, 0.3)}, "LIN")
    assert g["pass"] and g["applicable"] is False and RU.gate(c5, {}, None) is None


def test_extras_run_19_permutations_and_every_ablation_of_accepted_kind(c1, monkeypatch):
    calls = []
    u = run(c1, monkeypatch, table(c1, GBM=toward(c1, 0.5)), calls, extras=True)
    perm = [x for x in calls if x[1] == "C2k"]
    assert [x[3] for x in perm] == list(range(1, 20)) and all(x[2]["inner"] == "gbm" and x[2]["block_len"] == 22 for x in perm)
    abl = {x[1]: x[2] for x in calls if x[1].startswith("F.abl_")}
    assert set(abl) == {i for i in LD.IDS[1] if i.startswith("F.abl_")} and abl["F.abl_ℓ"]["use_ell"] is False and "ER" not in abl["F.abl_ER"]["blocks"]
    assert u["c2"]["p"] == pytest.approx((1 + u["c2"]["n_le"]) / 20) and len(u["abl"]) == 6


def test_anc_accepted_has_no_k2_and_no_ablation(c1, monkeypatch):
    f0 = c1["f0"]
    u = run(c1, monkeypatch, table(c1, LIN=f0 + 0.0, GBM=f0 + 0.0), extras=True)
    assert u["chain"] == ["ANC"] and u["accepted"] and u["c2"] is None and u["abl"] == []


def test_record_values_cover_computed_pairs_only_and_G_never(c1, monkeypatch):
    u = run(c1, monkeypatch, table(c1, GBM=toward(c1, 0.5)), extras=True)
    v = RU.record_values(u)
    assert set(v) == set(LD.IDS[1]) - {"G"} and v["F"] == u["scores"]["F"]["d1"] and v["C2k"] == pytest.approx(np.mean(u["c2"]["d1_perm"]))
    w = RU.record_values(run(c1, monkeypatch, table(c1, ANC=c1["f0"], LIN=c1["f0"], GBM=c1["f0"])))
    assert not any(k.startswith("F.abl_") or k == "C2k" for k in w) and w["F"] == w["B0"]


def test_run_ids_per_h_and_diagnostics():
    assert RU.run_ids(1) == ["ANC", "LIN", "LINk", "GBM", "GBMp", "D1H", "GBM.nr"]
    assert RU.run_ids(5) == ["ANC", "LIN", "LINk", "GBM", "GBMp", "GBM.nr", "LIN.cp"]
    assert RU.run_ids(22) == ["ANC", "LIN", "LINk"]


def test_embargo_passed_explicitly_equal_to_h(c1, monkeypatch):
    seen = []
    from models_v2.gl3v.t4c7 import walk as W
    monkeypatch.setattr(W, "walk", lambda rows, var, spec, tree: seen.append(spec.embargo) or (np.zeros(len(rows.y)), []))
    RU.lnf(c1, "x", "ANC", LD.recipe(1, "ANC"))
    RU.lnf(SY.ctx(22, n=400), "y", "ANC", LD.recipe(22, "ANC"))
    assert seen == [1, 22]
