"""AL-CORE-T, тестировщик: мир синтетики S-AL (S_AL_SPEC разд. 4, 5.1, 8; GATES_AL C.G3). Ряды AM, AMT, AMP; rv := Y до слоёв; метки NaN; признаки своего вида побитно; ln F⁰ = W5-G-формула.
Известные ответы строятся здесь независимо (формулы разд. 5.1 и `cm_model.forward`); боевой путь — `al_world.ctx`. Реальная RV t⁺ не читается: сторож `amd_guard` (READ_LOG без rv).
Сиды, g_s и сценарии — `test_s18_al_world_seeds.py`; мутанты (AL-M3, M7) — `test_s18_al_world_mut.py`. Ничего не пишется в data/, docs/, реестр, CHECKPOINT (класс № 145)."""
import numpy as np
import pandas as pd
import pytest

import test_s18_al_h as H

KINDS = ("AM", "AMT", "AMP")
FCOLS = ["Hc", "Hp", "sc", "sp", "su", "c", "c_m", "p", "p_m"]
_y: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


def W():
    return H.real("world")


def y_of(scen: str, r: int = 0):
    k = (scen, r, id(W()))
    if k not in _y:
        _y[k] = W().y_of(scen, "tune", r)
    return _y[k]


def test_window_is_the_amd_window_without_rv():
    from models_v2.s18 import amd_world as AW
    x, gap, w5 = W().window()
    x0, gap0, w50 = AW.window()
    assert x is x0 or (x.equals(x0) and np.array_equal(gap, gap0) and w5.equals(w50))
    assert "rv" not in x.columns and len(x) == H.N == len(gap) == len(w5) and (x["t_plus"] > x["d"]).all()


@pytest.mark.parametrize("kind", KINDS)
def test_ctx_rv_is_y_labels_nan_features_are_own_file_bitwise(kind):
    c = W().ctx(kind, y_of("mem"))
    assert np.array_equal(c.rv, y_of("mem")) and np.array_equal(c.x["rv"].to_numpy(float), y_of("mem"))
    assert np.isnan(c.D.labc).all() and np.isnan(c.D.labp).all()
    f = pd.read_parquet(H.ROOT / ("data/regen/harj_struct/AM/feat_%s.parquet" % kind.lower()), columns=FCOLS)
    g = lambda k: f[k].to_numpy(float)[f.index.get_indexer(pd.DatetimeIndex(c.x["d"]))]
    want = dict(Hc=g("Hc"), Hp=g("Hp"), sc=g("sc"), sp=g("sp"), su=g("su"), zc=np.log(g("c") / g("c_m")), zp=np.log(g("p") / g("p_m")))
    assert all(np.array_equal(getattr(c.D, k), v) for k, v in want.items())


def test_three_kinds_have_pairwise_different_features_control_of_strength():
    ds = {k: W().ctx(k, y_of("null")).D for k in KINDS}
    for a, b in (("AM", "AMT"), ("AM", "AMP"), ("AMT", "AMP")):
        assert not all(np.array_equal(getattr(ds[a], k), getattr(ds[b], k)) for k in ("Hc", "Hp", "sc", "sp", "su", "zc", "zp")), (a, b)


def test_lnf0_independent_bitwise_equals_ctx_all_kinds_and_does_not_depend_on_y():
    w = W()
    x, _, w5 = w.window()
    on = (w5["gap"].to_numpy() == 1) & w5["refit_date"].notna().to_numpy()
    pi = x["pi"].to_numpy(float)
    lnf0 = (1.0 - pi) * np.log(x["M"].to_numpy(float)) + pi * np.log(x["C"].to_numpy(float)) + np.where(on, w5["beta"].to_numpy(float), 0.0)
    assert on.any() and np.array_equal(w.world()["lnf0"], lnf0) and np.array_equal(w.world()["pi"], pi)
    for k in KINDS:
        for scen in ("mem", "null"):                                     # доверие и уровень заморожены: от Y не зависят
            c = w.ctx(k, y_of(scen))
            assert np.array_equal(c.lnf0, lnf0) and np.array_equal(c.lv.pi, pi), (k, scen)
    assert not np.array_equal(y_of("mem"), y_of("null"))


def test_world_is_y_independent_with_declared_active_mask():
    w = W().world()
    assert int(w["act"].sum()) == 1549 and w["n_pool"][max(w["n_pool"])] == 2192
    assert pd.Timestamp(w["d"][w["act"]].iloc[0]) == pd.Timestamp("2020-08-03")
    assert all(not w["act"][a] or n >= 630 for a, n in w["n_pool"].items())


def test_importing_world_installs_guard_first_before_any_read():
    from models_v2.s18 import amd_guard as G
    m = W()
    G.uninstall()
    G.reset()
    assert not G.installed()
    m.__spec__.loader.exec_module(m)                  # код модуля исполнен заново: сторож ставится первой строкой, до чтения parquet
    assert G.installed()
    m.world()
    assert G.READ_LOG and not G.leaked()


@pytest.mark.parametrize("kind", KINDS)
def test_layers_receive_synthetic_y_not_file_rv(monkeypatch, kind):
    from models_v2.s15 import de_e1_state as E1
    from models_v2.s16 import x1_w5_gap as W5
    from models_v2.s18 import cm_layers as CL
    y, seen, r1, r2 = y_of("mem"), {}, E1.run, W5.walk
    c = W().ctx(kind, y)

    def s1(*a, **k):
        seen["e1"] = np.asarray(a[0], float).copy()
        return r1(*a, **k)

    def s2(*a, **k):
        seen["w5"] = np.asarray(a[2], float).copy()
        return r2(*a, **k)

    monkeypatch.setattr(E1, "run", s1)
    monkeypatch.setattr(W5, "walk", s2)
    CL.layers(c.x, c.x["C"].to_numpy(float), c.gap)
    assert np.array_equal(seen["e1"], y) and np.array_equal(seen["w5"], y)
    assert not np.array_equal(seen["e1"], y_of("null"))                       # контроль силы: другой Y отличим


def test_ctx_rejects_bad_y_and_unknown_kind():
    for bad in (np.ones(100), np.r_[np.nan, np.ones(H.N - 1)], np.r_[0.0, np.ones(H.N - 1)], -np.ones(H.N)):
        with pytest.raises(SystemExit):
            W().ctx("AM", bad)
    for k in ("AMX", "RCK", ""):
        with pytest.raises(SystemExit):
            W().ctx(k, np.ones(H.N))


def test_y_is_exp_lnf_star_times_z_bitwise_for_three_scenarios_and_null():
    w = W()
    for scen in ("mem", "int", "weak"):
        assert np.array_equal(y_of(scen), np.exp(w.lnF_star(scen)) * w.z_of("tune", 0)), scen
    assert np.array_equal(y_of("null"), np.exp(w.world()["lnf0"]) * w.z_of("tune", 0))
    assert np.isfinite(y_of("int")).all() and (y_of("int") > 0).all()
