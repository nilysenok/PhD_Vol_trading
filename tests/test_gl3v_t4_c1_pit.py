"""T4-T: «будущее не меняет прошлое» для ступеней цикла 1 на синтетическом кадре; «закрыто + 1» (MT4-01), множитель L1 по будущему,
проверка `c1_pit.run` (VERIFY_C1 З5: конверсию L1 она не проверяет — xfail strict)."""
import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t4_helpers import channels_of, caught, mutant, perturbed, real, synth_frame

S, LD, PIT = real("c1_stage"), real("c1_ladder"), real("c1_pit")
T0, T1 = pd.Timestamp("2019-07-01"), pd.Timestamp("2019-08-01")
LEAK_WALK = ("lf, info = fn(st.train, st.test)", 'lf, info = fn(np.flatnonzero((fr["date"] < st.start).to_numpy()), st.test)')


@pytest.fixture(scope="module")
def ctx():
    fr = synth_frame(0)
    return fr, perturbed(fr, T0, T1), S.steps_of(fr)


def _g(fr, c):
    return fr[c].to_numpy(float)


BUILD = {
    "pool_fit": lambda M, fr, st: M.pool(fr, st, np.c_[_g(fr, "lh"), _g(fr, "lx"), _g(fr, "ll")], "fit")[0],
    "pool_hier": lambda M, fr, st: M.pool(fr, st, np.c_[_g(fr, "lh"), _g(fr, "lx"), _g(fr, "ll")], "hier")[0],
    "x1_state": lambda M, fr, st: M.xmix(fr, st, _g(fr, "lh"), 0.5 * (_g(fr, "lx") + _g(fr, "ll")), fr["e"].to_numpy(int), True)[0],
    "x1n_common": lambda M, fr, st: M.xmix(fr, st, _g(fr, "lh"), 0.5 * (_g(fr, "lx") + _g(fr, "ll")), fr["e"].to_numpy(int), False)[0],
    "level_l1": lambda M, fr, st: M.level(fr, st, _g(fr, "lh"), "l1")[0],
    "level_l2": lambda M, fr, st: M.level(fr, st, _g(fr, "lh"), "l2")[0],
    "ridge_w": lambda M, fr, st: M.ridge(fr, st, _g(fr, "lh"), _g(fr, "xW")[:, None])[0],
    "ridge_d": lambda M, fr, st: M.ridge(fr, st, _g(fr, "lh"), _g(fr, "xD")[:, None])[0],
}


def _pit(M, name, ctx_):
    fr, f2, st = ctx_
    rows = (fr["date"] < T1).to_numpy()
    a, b = BUILD[name](M, fr, st), BUILD[name](M, f2, st)
    assert np.array_equal(a[rows], b[rows]), f"{name}: будущее (цели с t⁺ ≥ {T0.date()}, строки ≥ {T1.date()}) меняет прогноз прошлого"


@pytest.mark.parametrize("name", list(BUILD))
def test_stage_pit_honest_and_closed_plus_one_caught(name, ctx):
    _pit(S, name, ctx)
    m = mutant("c1_stage", LEAK_WALK, tag="walk_closed_plus_one")
    assert caught(_pit, m, name, ctx), f"{name}: «закрыто + 1» (обучение по date < начала месяца) не поймано"


# ---------- множитель L1 в конверсии каналов (VERIFY З5) ----------
def _chan_pit(L, ctx_):
    fr, f2, st = ctx_
    rows = (fr["date"] < T1).to_numpy()
    a, b = L.make_channels(fr, st, "C"), L.make_channels(f2, st, "C")
    for v in a:
        for k in "HXL":
            assert np.array_equal(a[v][k][rows], b[v][k][rows]), f"L1-конверсия {v}/{k}: будущее меняет канал прошлого"


LEAK_L1 = ("arr = [S.level(fr, steps, a, \"l1\", S.MIN_POOL)[0] for a in arr]",
           "arr = [a + np.log(np.mean(fr['y'].to_numpy(float) / np.exp(a))) for a in arr]")


def test_l1_conversion_pit_and_whole_sample_multiplier_caught(ctx):
    _chan_pit(LD, ctx)
    assert caught(_chan_pit, mutant("c1_ladder", LEAK_L1, tag="l1_whole_sample"), ctx)
    assert caught(_chan_pit, mutant("c1_ladder", tag="l1_conv_closed_plus_one", bind={"S": mutant("c1_stage", LEAK_WALK, tag="walk_cp1_l1")}), ctx)


def test_l1_conversion_known_answer_and_min_pool_126(ctx):
    fr, _, st = ctx
    fr = fr.copy()
    for c in ("lh", "lx", "ll", "lx42", "ll42"):
        fr[c] = np.log(fr["y"].to_numpy(float)) - np.log(3.0)   # y ≡ 3·F: множитель c = ln 3 точно

    def chk(L):
        out = L.make_channels(fr, st, "C")["geo"]["H"]
        raw = _g(fr, "lh")
        for s in st:
            n = int(fr["date"].iloc[s.train].nunique())
            got, want = out[s.test], (raw[s.test] + np.log(3.0) if n >= 126 else raw[s.test])
            assert np.allclose(got, want, atol=1e-12), f"шаг {s.start.date()}: сессий {n}"
        assert any(126 <= int(fr["date"].iloc[s.train].nunique()) < 252 for s in st)
    chk(LD)
    assert caught(chk, mutant("c1_ladder", ('S.level(fr, steps, a, "l1", S.MIN_POOL)', 'S.level(fr, steps, a, "l1", S.MIN_CORR)'), tag="l1_min252"))


# ---------- c1_pit.run на синтетике ----------
@pytest.fixture
def pit_env(monkeypatch, ctx):
    fr = ctx[0]
    monkeypatch.setattr(LD, "make_frame", lambda h, scale, m10: fr)
    return fr


def test_c1_pit_run_honest_passes_and_catches_closed_plus_one(pit_env, monkeypatch, capsys):
    PIT.run(pit_env)   # честный путь не падает
    assert "PIT: все проверки пройдены" in capsys.readouterr().out
    bad = mutant("c1_stage", LEAK_WALK, tag="pit_walk_cp1")
    monkeypatch.setattr(LD, "S", bad)
    monkeypatch.setattr(PIT, "S", bad)
    with pytest.raises(SystemExit):
        PIT.run(pit_env)


@pytest.mark.xfail(strict=True, reason="VERIFY_C1 З5: c1_pit.run подменяет канал ПОСЛЕ конверсии L1 (make_channels на исходном кадре) — "
                                       "утечка множителя L1 по всей выборке не ловится")
def test_c1_pit_run_catches_leak_inside_l1_conversion(pit_env, monkeypatch):
    leaky = mutant("c1_ladder", LEAK_L1, tag="pit_l1_whole_sample")
    leaky.make_frame = lambda h, scale, m10: pit_env
    monkeypatch.setattr(PIT, "LD", leaky)
    with pytest.raises(SystemExit):
        PIT.run(pit_env)
