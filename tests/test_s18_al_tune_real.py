"""AL-TUNE-T, тестировщик: боевой путь `al_tune.one` на настроечном сиде r = 0, S-mem (S_AL_SPEC разд. 5.5; GATES_AL N.G1, N.G3).
Один повтор целиком (ряды AM, AMT, обе процедуры `al_rule.walk2`): Н.1 без замечаний; сиды — только [20261114, 270, 1, 0]; share_e новой выше старой и порядок величин совпадает с пробой архитектора
(разд. 5.7: share_new ≈ 0,216, share_old ≈ 0,073 на r = 0 — допуск 0,05, это не подгонка, а проверка, что боевой путь считает ту же меру). Все 16 повторов — под `AL_SLOW=1`.
Реальные данные читаются только через `al_world` (сторож `amd_guard`); ничего не пишется (класс № 145)."""
import os

import pytest

import test_s18_al_tune_h as TH

_c: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    TH.reset()


def real_one():
    if "o" not in _c:
        from models_v2.s18 import iv_syn
        seen, orig = [], iv_syn.noise

        def noise(rng, n, kind="cal"):
            seen.append([int(v) for v in rng.bit_generator.seed_seq.entropy])
            return orig(rng, n, kind)
        iv_syn.noise = noise
        try:
            _c["o"] = TH.T().one(("mem", 0))
        finally:
            iv_syn.noise = orig
        _c["seen"] = seen
    return _c["o"], _c["seen"]


def test_one_r0_n1_clean_and_only_tune_seed_r0():
    o, seen = real_one()
    assert o["bad"] == [] and o["scen"] == "mem" and o["r"] == 0
    assert seen == [[20261114, 270, 1, 0]]
    f = o["f"]
    assert f["n1m"] > 0 and f["n1t"] > 0 and f["n1c"] > 0           # ничьи есть и λ* в них действительно менялся: Н.1 не вырожден (№ 184)
    assert f["n1c"] <= f["n1t"]                                       # λ* меняется только в ничьих


def test_one_r0_shares_match_architect_probe_and_new_beats_old():
    o, _ = real_one()
    f, g = o["f"], TH.GS["mem"]
    sh = {p: (f["e.AMT.%s" % p] - f["e.AM.%s" % p]) / g for p in ("old", "new")}
    assert sh["new"] > sh["old"] > 0
    assert sh["new"] == pytest.approx(0.216, abs=0.05) and sh["old"] == pytest.approx(0.073, abs=0.05)
    assert all(f["e.%s.%s" % (k, p)] > 0 for k in TH.KINDS for p in ("old", "new"))   # e ≥ 0 по определению (ℓ(F*, F) ≥ 0)


def test_one_r0_measures_are_distinct_numbers_not_copies():
    o, _ = real_one()
    f = o["f"]
    for p in ("old", "new"):
        v = {m: f["%s.AM.%s" % (m, p)] for m in ("e", "efr", "q")}
        assert len({round(x, 12) for x in v.values()}) == 3          # F, F_fr и реализованная QLIKE — разные величины
    assert 0.0 <= f["tf.AM"] <= 1.0 and 0.0 <= f["chg.AM"] <= f["tf.AM"] + 1e-12


@pytest.mark.skipif(os.environ.get("AL_SLOW") != "1", reason="AL_SLOW=1: 16 повторов боевого прогона")
def test_slow_all_tune_reps_n1_clean_and_seeds():
    seen_all = []
    from models_v2.s18 import iv_syn
    orig = iv_syn.noise

    def noise(rng, n, kind="cal"):
        seen_all.append([int(v) for v in rng.bit_generator.seed_seq.entropy])
        return orig(rng, n, kind)
    iv_syn.noise = noise
    try:
        for scen in TH.SCENS:
            for r in range(1, 16):
                assert TH.T().one((scen, r))["bad"] == []
    finally:
        iv_syn.noise = orig
    assert all(s[:3] == [20261114, 270, 1] and 1 <= s[3] < 16 for s in seen_all) and len(seen_all) == 45
