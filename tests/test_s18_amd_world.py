"""AMD-T1, тестировщик: мир синтетики К2 без реальной RV t⁺ (AMD_PLAN разд. 3.3, 7.1, 8; мутации М1 а/б/в, М6; g_s0 = `A.g_s.0` побитно).
Известные ответы строятся здесь независимо (формулы из плана и сохранённая таблица `S_AM_SYN.csv`); боевой путь — `amd_guard`, `amd_world`.
Мутанты — копии модулей в каталоге AMD_MUT_DIR (`amd_guard.py`, `amd_world.py`); тесты `*mut*` обязаны падать на мутанте и проходить на боевом коде.
Реальная RV t⁺ не читается: чтение parquet на уровне pyarrow отказывает (AssertionError) до чтения при колонке rv или без явных колонок (`test_s18_amd_h.spy_on`).
Ничего не пишет в data/, docs/, реестр, CHECKPOINT (класс № 145); сторож pandas после модуля снимается."""
import numpy as np
import pandas as pd
import pytest

import test_s18_amd_h as H

ORIG = pd.read_parquet
GS0 = 0.0027506422160194213
_y: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _env():
    H.spy_on()
    if "amd_guard" in H._cache:
        H._cache["amd_guard"].install()
    yield
    H.spy_off()
    H.restore_pandas(ORIG)


def Wd():
    return H.mod("world")


def Gd():
    return H.mod("guard")


def y_of(scen: str, r: int = 0):
    if (scen, r) not in _y:
        _y[(scen, r)] = Wd().y_of(scen, r)
    return _y[(scen, r)]


def noise(r: int):
    from models_v2.s18 import iv_syn as IS
    return IS.noise(np.random.default_rng(np.random.SeedSequence([*H.SEED, r])), H.N, "cal")


# ----- сторож (М1а) -----

def test_mut_m1a_guard_default_columns_without_rv_and_explicit_rv_refused(tmp_path):
    G = Gd()
    Wd()
    G.install()
    G.reset()
    p = tmp_path / "a.parquet"
    pd.DataFrame(dict(d=[1, 2], rv=[3.0, 4.0], v=[5.0, 6.0])).to_parquet(p)
    assert list(pd.read_parquet(p).columns) == ["d", "v"]
    assert G.READ_LOG and all("rv" not in cols for _, cols in G.READ_LOG) and not G.leaked()
    for cols in (["d", "rv"], ["rv"]):
        with pytest.raises(SystemExit):
            pd.read_parquet(p, columns=cols)
    assert not G.leaked()


def test_mut_m1a_real_world_reads_have_explicit_columns_without_rv():
    W, G = Wd(), Gd()
    W.window()
    W.world()
    assert not G.leaked() and G.READ_LOG
    srcs = [p for p, _ in H.READS]            # pandas отдаёт pyarrow открытый файл: имя — внутри repr
    for name in ("x1.parquet", "w5g.parquet", "feat_am.parquet", "feat_amt.parquet"):
        assert any(name in s for s in srcs), name
    assert all(cols is not None and "rv" not in cols for _, cols in H.READS)
    assert all("rv" not in cols for _, cols in G.READ_LOG)


def test_window_has_no_rv_column_and_declared_shape():
    x, gap, w5 = Wd().window()
    assert list(x.columns) == Wd().XCOLS and "rv" not in x.columns
    assert len(x) == H.N == len(gap) == len(w5) and list(w5.columns) == ["d", "gap", "beta", "refit_date"]
    assert x["d"].is_monotonic_increasing and (pd.to_datetime(w5["d"]).to_numpy() == x["d"].to_numpy()).all()
    assert (x["t_plus"] > x["d"]).all()


# ----- ctx: rv := Y до слоёв (М1б) -----

@pytest.mark.parametrize("kind", ["AM", "AMT"])
def test_ctx_rv_is_y_labels_nan_features_own_file(kind):
    W, y = Wd(), y_of("mem", 0)
    c = W.ctx(kind, y)
    assert np.array_equal(c.rv, y) and np.array_equal(c.x["rv"].to_numpy(float), y)
    assert np.isnan(c.D.labc).all() and np.isnan(c.D.labp).all()
    f = pd.read_parquet(H.ROOT / ("data/regen/harj_struct/AM/feat_%s.parquet" % kind.lower()), columns=W.FCOLS)
    g = lambda k: f[k].to_numpy(float)[f.index.get_indexer(pd.DatetimeIndex(c.x["d"]))]
    assert all(np.array_equal(getattr(c.D, k), v) for k, v in dict(Hc=g("Hc"), Hp=g("Hp"), sc=g("sc"), sp=g("sp"), su=g("su"), zc=np.log(g("c") / g("c_m")), zp=np.log(g("p") / g("p_m"))).items())


def test_kinds_differ_in_features_control_of_strength():
    W, y = Wd(), y_of("null", 0)
    a, b = W.ctx("AM", y).D, W.ctx("AMT", y).D
    assert not all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("Hc", "Hp", "sc", "sp", "su", "zc", "zp"))


@pytest.mark.parametrize("kind", ["AM", "AMT"])
def test_mut_m1b_layers_receive_synthetic_y_not_file_rv(monkeypatch, kind):
    from models_v2.s15 import de_e1_state as E1
    from models_v2.s16 import x1_w5_gap as W5
    from models_v2.s18 import cm_layers as CL
    y = y_of("mem", 0)
    c, seen, r1, r2 = Wd().ctx(kind, y), {}, E1.run, W5.walk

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
    assert not np.array_equal(seen["e1"], y_of("null", 0))                 # контроль силы: другой Y отличим


def test_ctx_rejects_bad_y():
    W = Wd()
    for bad in (np.ones(100), np.r_[np.nan, np.ones(H.N - 1)], np.r_[0.0, np.ones(H.N - 1)]):
        with pytest.raises(SystemExit):
            W.ctx("AM", bad)
    with pytest.raises(SystemExit):
        W.ctx("AMP", np.ones(H.N))


# ----- запрещённые вызовы (М1в) -----

def test_scanner_known_answers():
    f = H.forbidden_refs
    assert f("from models_v2.s18 import am_syn as AS\nAS.noise_of(1)\nimport numpy as np") == []
    assert f("from models_v2.s18 import am_walk as W\nW.ctx('AM')") == ["am_walk.ctx"]
    assert f("from models_v2.s18.am_walk import ctx\nctx('AM')") == ["am_walk.ctx"]
    assert f("import models_v2.s18.am_walk as W\nW.ctx('AM')") == ["am_walk.ctx"]
    assert f("import models_v2.s18.am_walk\nmodels_v2.s18.am_walk.inputs()") == ["am_walk.inputs"]
    assert f("from models_v2.s16 import x1_w3_core as C\nC.load()") == ["x1_w3_core.load"]
    assert f("from models_v2.s16.x1_w3_core import load\nload()") == ["x1_w3_core.load"]
    assert f("from models_v2.s18 import cm_layers as CL\nCL.inputs()") == ["cm_layers.inputs"]
    assert f("from models_v2.s18.cm_layers import inputs") == ["cm_layers.inputs"]
    assert f("from models_v2.s18 import cm_layers as CL\nCL.layers(x, c, g)\nfrom models_v2.s18 import am_walk as W\nW.KINDS") == []


def test_mut_m1c_amd_sources_do_not_import_forbidden_entry_points():
    src = H.amd_sources()
    assert {"amd_guard.py", "amd_world.py", "amd_walk.py"} <= set(src)
    for name, p in src.items():
        assert H.forbidden_refs(p.read_text(encoding="utf-8")) == [], name


def test_mut_m1c_ctx_never_calls_am_walk_ctx_x1_load_cm_inputs(monkeypatch):
    from models_v2.s16 import x1_w3_core as C3
    from models_v2.s18 import am_walk as AWK
    from models_v2.s18 import cm_layers as CL

    def bomb(*a, **k):
        raise AssertionError("запрещённый вход, читающий реальную RV t⁺")

    monkeypatch.setattr(AWK, "ctx", bomb)
    monkeypatch.setattr(AWK, "inputs", bomb)
    monkeypatch.setattr(C3, "load", bomb)
    monkeypatch.setattr(CL, "inputs", bomb)
    c = Wd().ctx("AM", y_of("null", 0))
    assert np.array_equal(c.rv, y_of("null", 0))


# ----- известные ответы мира -----

def test_theta_mem_is_declared_and_k_is_zero():
    from models_v2.s18 import am_syn as AS
    assert AS.theta_mem(Wd().K_MEM) == (1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    csv = pd.read_csv(H.ROOT / "docs/otchety/harj_struct/S_AM_SYN.csv").set_index("key")["value"]
    assert float(csv["A.k"]) == 0.0


def test_g_s0_bitwise_equals_saved_and_independent_recompute():
    import torch
    from models_v2.s18 import cm_model as CM
    W = Wd()
    csv = pd.read_csv(H.ROOT / "docs/otchety/harj_struct/S_AM_SYN.csv", dtype=str).set_index("key")["value"]     # str: быстрый парсер pandas теряет последний бит
    g = W.g_s0()
    assert g == GS0 == float(csv["A.g_s.0"])                           # литерал GATES_AMD G1.2 и сохранённая таблица — побитно
    w, th = W.world(), torch.as_tensor(np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
    lm = {k: np.log(CM.forward(th, w["cs"][k].view(np.arange(H.N)), "CK")["M"].numpy()) for k in ("AM", "AMT")}
    r = np.exp(w["pi"] * (lm["AM"] - lm["AMT"]))[w["act"]]
    assert abs(float(np.mean(r - np.log(r) - 1.0)) / g - 1.0) < 1e-12
    assert 0 < g < 0.01


def test_active_mask_pool_sizes_and_first_active_date():
    from models_v2.s18 import r_loss as RL
    from models_v2.s18 import r_walk as RW
    w = Wd().world()
    c = w["cs"]["AM"]
    assert int(w["act"].sum()) == 1549 and w["n_pool"][max(w["n_pool"])] == 2192
    assert pd.Timestamp(w["d"][w["act"]].iloc[0]) == pd.Timestamp("2020-08-03")
    tp, d = c.x["t_plus"].to_numpy("datetime64[ns]"), c.x["d"].to_numpy("datetime64[ns]")
    for a, b in RW.month_bounds(c):
        P = RL.pool_of("CK", c.D, c.x, a)
        assert (tp[P] <= d[a]).all() and (np.diff(tp[P].astype("int64")) >= 0).all() and len(P) == w["n_pool"][a]
        assert bool(w["act"][a:b].all()) == (len(P) >= 630) and bool(w["act"][a:b].any()) == (len(P) >= 630)


def test_lnf0_independent_bitwise_and_equals_ctx_both_kinds():
    W = Wd()
    x, _, w5 = W.window()
    on = (w5["gap"].to_numpy() == 1) & w5["refit_date"].notna().to_numpy()
    pi, bg = x["pi"].to_numpy(float), np.where(on, w5["beta"].to_numpy(float), 0.0)
    lnf0 = (1.0 - pi) * np.log(x["M"].to_numpy(float)) + pi * np.log(x["C"].to_numpy(float)) + bg
    assert on.any() and np.array_equal(W.world()["lnf0"], lnf0) and np.array_equal(W.world()["pi"], pi)
    for k in W.KINDS:
        assert np.array_equal(W.ctx(k, y_of("null", 1)).lnf0, lnf0)


def test_y_known_answer_null_bitwise_mem_formula():
    import torch
    from models_v2.s18 import cm_model as CM
    W, w = Wd(), Wd().world()
    th = torch.as_tensor(np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
    lm = np.log(CM.forward(th, w["cs"]["AM"].view(np.arange(H.N)), "CK")["M"].numpy())
    for r in (0, 3):
        assert np.array_equal(y_of("null", r), np.exp(w["lnf0"]) * noise(r))
        np.testing.assert_allclose(y_of("mem", r), np.exp(w["lnf0"] + w["pi"] * lm) * noise(r), rtol=1e-12, atol=0)
    assert not np.array_equal(y_of("null", 0), y_of("null", 3)) and not np.array_equal(y_of("mem", 0), y_of("null", 0))
    assert np.isfinite(y_of("mem", 0)).all() and (y_of("mem", 0) > 0).all()
    with pytest.raises(SystemExit):
        W.y_of("real", 0)


# ----- Z из iv_syn.noise со своим seed (М6) -----

@pytest.mark.parametrize("scen", ["mem", "null"])
def test_mut_m6_noise_from_iv_syn_noise_with_declared_seed(monkeypatch, scen):
    from models_v2.s18 import iv_syn as IS
    W, calls, real = Wd(), [], IS.noise
    W.world()

    def spy(rng, n, kind, *a, **k):
        calls.append((list(np.atleast_1d(rng.bit_generator.seed_seq.entropy)), tuple(rng.bit_generator.seed_seq.spawn_key), n, kind))
        return real(rng, n, kind, *a, **k)

    monkeypatch.setattr(IS, "noise", spy)
    y = W.y_of(scen, 5)
    assert calls == [([*H.SEED, 5], (), H.N, "cal")]
    w = W.world()
    base = np.exp(w["lnf0"]) if scen == "null" else None
    if base is not None:
        assert np.array_equal(y, base * noise(5))
    assert not np.array_equal(y, W.y_of(scen, 6))
