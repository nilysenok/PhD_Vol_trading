"""W2/H, проверяющий (стадия 2): известные ответы и мутации на копиях модулей `wh_model`, `wh_walk` (копии грузятся из файла, в sys.modules не попадают).
Риски — `docs/otchety/harj_struct/W2/H/RISKS.md`: утечка через бары/вспомогательные цели, cut обучения, невырожденность абляций, координаты состояния между переоценками."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import torch  # noqa: F401  (первым: OpenMP, класс № 152)

from models_v2.s18 import wh_model as WM
from models_v2.s18 import wh_walk as WW

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
TH = np.array([2.0, 1.0, 0.05, 0.3, 8.0, 0.5, 0.02, 0.05])
NS = 40


def load_copy(tmp_path, name, repl=None):
    text = (S18 / (name + ".py")).read_text()
    for old, new in (repl or []):
        assert old in text, old
        text = text.replace(old, new)
    p = tmp_path / ("mut_%s.py" % name)
    p.write_text(text)
    spec = importlib.util.spec_from_file_location("mut_" + name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synth(seed=0, n=NS):
    rng = np.random.default_rng(seed)
    pr = rng.random((n, 53)) > 0.03
    y = np.where(pr, rng.chisquare(1, (n, 53)) * 0.05, 0.0)
    K = pr.sum(1)
    pb = np.linspace(2.0, 0.5, 53)
    m = np.where(pr, K[:, None] * pb / (pb * pr).sum(1)[:, None], 0.0)
    rv = y.sum(1)
    perm = np.array([np.r_[rng.permutation(np.flatnonzero(r)), []] for r in pr], dtype=object)
    P = np.tile(np.arange(53), (n, 1))
    for i, r in enumerate(pr):
        idx = np.flatnonzero(r)
        P[i, idx] = rng.permutation(idx)
    dates = pd.bdate_range("2017-01-03", periods=n)
    return dict(dates=dates, y=y, pr=pr, m=m, K=K, rv=rv, k1=rv * rng.uniform(0.8, 1.2, n), rvp=np.r_[rv[0], rv[:-1]], perm=P)


def psi(mod, st, th=TH, idx=None, kind="dyn", **kw):
    idx = np.arange(NS) if idx is None else idx
    return mod.psi_of(th, mod.Batch(st, idx, "k1", **kw), kind)


def test_nesting_and_nondegenerate_dynamics():
    st = synth()
    assert np.all(psi(WM, st, np.zeros(8)) == 0.0)
    th0 = TH.copy()
    th0[2] = 0.0
    p0 = psi(WM, st, th0)
    assert np.max(np.abs(p0 - np.log1p(np.expm1(TH[6]))) ) < 1e-12              # H1c: ψ = cN при Σw = 1
    assert np.max(np.abs(psi(WM, st) - p0)) > 1e-4                              # динамика действует (не вырождена)


def test_mutation_dynamics_collapsed_is_caught(tmp_path):
    m = load_copy(tmp_path, "wh_model", [("q = phi[j] * q + kap[j] * u", "q = phi[j] * q")])
    st = synth()
    th0 = TH.copy()
    th0[2] = 0.0
    assert np.max(np.abs(psi(m, st) - psi(m, st, th0))) < 1e-12                 # мутант схлопнут → тест невырожденности роняется


def test_pit_future_bars_do_not_change_state():
    st = synth()
    st2 = {**st, "y": st["y"].copy()}
    st2["y"][20:] *= 3.0
    assert np.array_equal(psi(WM, st, idx=np.arange(20)), psi(WM, st2, idx=np.arange(20)))


def test_mutation_next_session_bars_in_state_is_caught(tmp_path):
    m = load_copy(tmp_path, "wh_model", [('st["y"][idx], st["pr"][idx]', 'st["y"][np.minimum(idx + 1, len(st["y"]) - 1)], st["pr"][np.minimum(idx + 1, len(st["pr"]) - 1)]')])
    st = synth()
    st2 = {**st, "y": st["y"].copy()}
    st2["y"][20:] *= 3.0
    assert not np.array_equal(psi(m, st, idx=np.arange(19)), psi(m, st2, idx=np.arange(19)))


def test_aux_horizon_strictly_after_checkpoint(tmp_path):
    st = synth()
    B = WM.Batch(st, np.arange(NS), "k1")
    for i, j in enumerate(WM.CK):
        assert np.allclose(B.V[:, 0, i].numpy(), st["y"][:, j + 1:j + 7].sum(1))
        assert np.allclose(B.V[:, 1, i].numpy(), st["y"][:, j + 1:].sum(1))
    m = load_copy(tmp_path, "wh_model", [("HZ[0, _i, _j + 1:_j + 7] = True", "HZ[0, _i, _j:_j + 7] = True")])
    Bm = m.Batch(st, np.arange(NS), "k1")
    assert not np.allclose(Bm.V[:, 0, 0].numpy(), st["y"][:, 6:12].sum(1))


def test_perm_dynamics_change_but_aggregate_does_not(tmp_path):
    st = synth()
    assert np.max(np.abs(psi(WM, st) - psi(WM, st, perm=True))) > 1e-4
    ths = np.array([6.0, 0.5, 0.5, 0.0, 0.0])
    assert np.max(np.abs(psi(WM, st, ths, kind="stat") - psi(WM, st, ths, kind="stat", perm=True))) < 1e-12
    m = load_copy(tmp_path, "wh_model", [("        if perm:", "        if False:")])
    assert np.max(np.abs(psi(m, st) - psi(m, st, perm=True))) == 0.0            # мутант: перестановка не действует → контроль вырожден


def fake_env(st):
    return SimpleNamespace(st=st, pos_d=np.arange(NS), tp=pd.DatetimeIndex(st["dates"]) + pd.Timedelta(days=1), s0=0)


def test_cut_sessions_never_after_last_closed_pair(tmp_path):
    st = synth()
    E = fake_env(st)
    T = np.arange(10, 25)
    s = WW.cut_sessions(E, T)
    assert st["dates"][s].max() <= E.tp[T].max() and s.min() == 0
    m = load_copy(tmp_path, "wh_walk", [('E.st["dates"], cut, side="right")', 'E.st["dates"], cut, side="right") + 1')])
    sm = m.cut_sessions(E, T)
    assert st["dates"][sm].max() > E.tp[T].max()                                 # «закрыто + 1» виден условием теста


def test_off_mode_zeroes_kappa_and_mutation_is_caught(tmp_path):
    st = synth()
    E = fake_env(st)
    days = np.arange(NS)
    off = WW.predict(E, "W2-H1c", TH, days, "off")
    assert np.max(np.abs(off - np.log1p(np.expm1(TH[6])))) < 1e-12
    assert np.max(np.abs(off - WW.predict(E, "W2-H1c", TH, days, ""))) > 1e-4
    m = load_copy(tmp_path, "wh_walk", [("        th[2] = 0.0", "        th[2] = th[2]")])
    assert np.max(np.abs(m.predict(E, "W2-H1c", TH, days, "off") - np.log1p(np.expm1(TH[6])))) > 1e-4


def test_phi_cap_below_0999():
    assert WM.PHI_MAX < 0.999 + 1e-15 and 0.999 * 0.99999 < WM.PHI_MAX


# --- реальные выходы: координаты состояния между переоценками (№ 146) ---
OUT = ROOT / "data/regen/harj_struct/W2/H"
NM = ("a0", "a1", "k0", "b1", "nu", "phN", "cN", "cA")


@pytest.mark.skipif(not (OUT / "W2-H1.parquet").exists() or not (OUT / "store/wh_store.npz").exists(), reason="нет выходов H")
def test_real_C_equals_own_month_theta_and_other_month_theta_is_caught():
    from models_v2.s18 import wh_data as WD
    st = WD.load()
    df = pd.read_parquet(OUT / "W2-H1.parquet")
    pos = st["dates"].get_indexer(pd.DatetimeIndex(df["d"]))
    assert (pos >= 0).all()
    ok = df["ok_day"].to_numpy(bool)

    def expect(th_rows):
        out = df["cfg8"].to_numpy(float).copy()
        for k, g in df.groupby(th_rows.apply(tuple, axis=1)):
            ix = g.index.to_numpy()
            ix = ix[ok[ix]]
            if len(ix) and k[2] > 0:
                out[ix] = df["cfg8"].to_numpy(float)[ix] * np.exp(WM.psi_of(np.array(k), WM.Batch(st, pos[ix], "k1"), "dyn"))
        return out
    act = (df["active"] & (df["lam"] > 0)).to_numpy()
    own = expect(df[list(NM)])
    assert np.max(np.abs(np.log(own[act] / df["C"].to_numpy(float)[act]))) < 1e-9
    prev = df[list(NM)].shift(1).fillna(0.0)                                     # мутант: параметры соседнего месяца
    assert np.max(np.abs(np.log(expect(prev)[act] / df["C"].to_numpy(float)[act]))) > 1e-4
