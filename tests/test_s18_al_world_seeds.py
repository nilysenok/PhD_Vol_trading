"""AL-CORE-T, тестировщик: сценарии, g_s, сиды и сторож мира S-AL (S_AL_SPEC разд. 5.1–5.3; GATES_AL C.G3).
g_s пересчитан здесь независимо (`cm_model.forward` по S-AM и S-AMT, активные дни) и сверен с числами спецификации; сиды — `iv_syn.noise(default_rng(SeedSequence(...)), 2198, "cal")`.
Проверочный набор Z НЕ генерируется: `iv_syn.noise` подменён шпионом, который записывает сид и возвращает единицы (сиды проверочного набора до прогона AL-SYN не запускаются).
Ничего не пишется в data/, docs/, реестр, CHECKPOINT (класс № 145); сторож `amd_guard` и `pandas.read_parquet` возвращаются."""
import numpy as np
import pandas as pd
import pytest

import test_s18_al_h as H

TH = {"mem": (1.0, 1.0, 0.0, 0.0, 0.0, 0.0), "int": (0.5, 0.5, 0.0, 0.0, 1.0, 1.0), "weak": (0.3, 0.3, 0.0, 0.0, 0.0, 0.0)}
GS = {"mem": 0.0027506422160194213, "int": 0.009391501795834312, "weak": 0.0002425164274928741}


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


def W():
    return H.real("world")


def lnm(kind: str, th):
    import torch
    from models_v2.s18 import cm_model as CM
    c = W().world()["cs"][kind]
    return np.log(CM.forward(torch.as_tensor(np.asarray(th, float)), c.view(np.arange(H.N)), "CK")["M"].numpy())


def g_independent(scen: str) -> float:
    w = W().world()
    r = np.exp(w["pi"] * (lnm("AM", TH[scen]) - lnm("AMT", TH[scen])))[w["act"]]
    return float(np.mean(r - np.log(r) - 1.0))


def test_g_s_mem_is_declared_bitwise_and_all_scenarios_equal_independent_recompute():
    w = W()
    assert w.g_s("mem") == GS["mem"]
    for s in TH:
        assert abs(w.g_s(s) / GS[s] - 1.0) < 1e-12, s
        assert abs(g_independent(s) / GS[s] - 1.0) < 1e-12, s
    assert GS["weak"] < GS["mem"] < GS["int"]                      # порядок сценариев объявлен (разд. 5.2)


def test_lnF_star_is_lnf0_plus_pi_ln_m_of_am_features_independent():
    w = W()
    wd = w.world()
    for s in TH:
        got = w.lnF_star(s)
        np.testing.assert_allclose(got, wd["lnf0"] + wd["pi"] * lnm("AM", TH[s]), rtol=1e-12, atol=0, err_msg=s)
        assert not np.array_equal(got, wd["lnf0"])                 # контроль силы: истина отличается от опорного уровня


def test_zero_theta_is_the_reference_level_null():
    w = W()
    assert np.array_equal(w.y_of("null", "tune", 1), np.exp(w.world()["lnf0"]) * w.z_of("tune", 1))


def noise(seed, r):
    from models_v2.s18 import iv_syn as IS
    return IS.noise(np.random.default_rng(np.random.SeedSequence([*seed, r])), H.N, "cal")


def test_tune_set_seeds_are_declared_and_distinct_from_forbidden_series():
    w = W()
    for r in (0, 1, 15):
        assert np.array_equal(w.z_of("tune", r), noise(H.SEED_TUNE, r))
    assert not np.array_equal(w.z_of("tune", 0), w.z_of("tune", 1))
    forbidden = [(20261113, 268), (20261114, 269), (20261114, 269, 998), (20261113,)]
    for r in range(16):
        z = w.z_of("tune", r)
        for f in forbidden:
            assert not np.array_equal(z, noise(f, r)), (f, r)


def test_valid_set_seed_and_one_noise_call_per_repeat_without_generating_real_z(monkeypatch):
    from models_v2.s18 import iv_syn as IS
    calls = []

    def spy(rng, n, kind, *a, **k):
        ss = rng.bit_generator.seed_seq
        calls.append((list(np.atleast_1d(ss.entropy)), tuple(ss.spawn_key), n, kind))
        return np.ones(n)

    monkeypatch.setattr(IS, "noise", spy)
    w = W()
    w.z_of("valid", 7)
    assert calls == [([*H.SEED_VALID, 7], (), H.N, "cal")]
    calls.clear()
    w.z_of("tune", 3)
    assert calls == [([*H.SEED_TUNE, 3], (), H.N, "cal")]
    calls.clear()
    w.y_of("mem", "valid", 2)
    assert len(calls) == 1 and calls[0][0] == [*H.SEED_VALID, 2]       # один вызов шума на повтор


def test_unknown_set_or_scenario_is_refused():
    for bad in ("test", "valid2", ""):
        with pytest.raises((SystemExit, ValueError, KeyError)):
            W().z_of(bad, 0)
    with pytest.raises((SystemExit, ValueError, KeyError)):
        W().y_of("real", "tune", 0)
    with pytest.raises((SystemExit, ValueError, KeyError)):
        W().g_s("real")


def test_guard_installed_read_log_has_no_rv_and_explicit_rv_is_refused(tmp_path):
    from models_v2.s18 import amd_guard as G
    W().world()
    G.install()
    G.reset()
    p = tmp_path / "a.parquet"
    pd.DataFrame(dict(d=[1, 2], rv=[3.0, 4.0], v=[5.0, 6.0])).to_parquet(p)
    assert list(pd.read_parquet(p).columns) == ["d", "v"] and G.READ_LOG and not G.leaked()       # без явных колонок сторож отрезает rv
    for cols in (["d", "rv"], ["rv"]):
        with pytest.raises(SystemExit):
            pd.read_parquet(p, columns=cols)
    assert not G.leaked()
    assert all("rv" not in cols for _, cols in G.READ_LOG)


def test_al_sources_do_not_import_forbidden_entry_points():
    import test_s18_amd_h as A
    for short in ("world", "rule"):
        assert A.forbidden_refs(H.source(short)) == [], short
    assert "G.install()" in H.source("world") or "amd_guard" in H.source("world")


def test_real_entry_points_are_never_called_by_ctx(monkeypatch):
    from models_v2.s16 import x1_w3_core as C3
    from models_v2.s18 import am_walk as AWK
    from models_v2.s18 import cm_layers as CL

    def bomb(*a, **k):
        raise AssertionError("запрещённый вход, читающий реальную RV t⁺")

    for mod, n in ((AWK, "ctx"), (AWK, "inputs"), (C3, "load"), (CL, "inputs")):
        monkeypatch.setattr(mod, n, bomb)
    y = W().y_of("null", "tune", 0)
    assert np.array_equal(W().ctx("AMP", y).rv, y)
