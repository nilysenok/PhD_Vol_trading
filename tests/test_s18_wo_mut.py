"""W4-O, независимая проверка: мутации M5 (контроль: сдвиг 0, ffill) и M7 (обучение по метке «победитель дня»). Подмены — в процессе (monkeypatch), файлы не правятся.
Y синтетическая (миры wo_syn), реальная RV не читается."""
import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import wo_chk as C
from models_v2.s18 import wo_data as OD
from models_v2.s18 import wo_model as OM
from models_v2.s18 import wo_syn as SY
from models_v2.s18 import wo_walk as WW


def _shift0(X, k=OD.SHIFT):
    return X.copy()


def _ffill(X, k=OD.SHIFT):
    out = np.full_like(X, np.nan)
    out[k:] = X[:-k]
    return pd.DataFrame(out).ffill().to_numpy()


def _cond(mp=None, seed=6):
    inp, y, _ = SY.world("cond", seed)
    return inp, y


def _ctrl_vs_const(inp, y):
    q = {v: float(np.mean(OM.qlike(y, WW.series(inp, y, v)["F"].to_numpy()))) for v in ("wo1b", "wo1c")}
    return 100 * (q["wo1c"] / q["wo1b"] - 1)


@pytest.mark.parametrize("mut", [_shift0, _ffill], ids=["M5_shift0", "M5_ffill"])
def test_m5_real_inputs_check_catches_control_mutation(monkeypatch, mut):
    monkeypatch.setattr(OD, "shift_back", mut)
    assert C.c_inp(OD.load()), "c_inp не поймал мутацию контроля"


def test_m5_shift0_control_equals_state_variant_and_syn_gate_catches(monkeypatch):
    base = _ctrl_vs_const(*_cond())
    assert base >= -0.5                              # честный контроль не лучше постоянного
    monkeypatch.setattr(OD, "shift_back", _shift0)
    inp, y = _cond()
    assert np.array_equal(inp["Xc"], inp["X"], equal_nan=True)
    assert _ctrl_vs_const(inp, y) < -0.5             # порог G7(г) cond_ctrl >= -0.5 ловит мутанта
    s1, s2 = WW.series(inp, y, "wo1"), WW.series(inp, y, "wo1c")
    assert np.array_equal(s1["F"].to_numpy(), s2["F"].to_numpy())


def _label_obj(w, X, h, r, lam, rho=OM.RIDGE):
    """Мутант M7: логистическая потеря на метке «K выиграл день» вместо конечной QLIKE."""
    a = np.clip(OM.alpha(w, X), 1e-9, 1 - 1e-9)
    lab = (OM.delta(r, h, 1.0) < 0).astype(float)
    sl = np.asarray(w, float).copy()
    sl[0] = 0.0
    L = -np.mean(lab * np.log(a) + (1 - lab) * np.log(1 - a)) + rho * sl @ sl
    return float(L), X.T @ (a - lab) / len(h) + 2.0 * rho * sl


def _a0(inp, y):
    s = WW.series(inp, y, "wo1")
    st = inp["X"][:, 1] > 0
    fit = (s["code"] == "fit").to_numpy()
    return float(s["alpha"][fit & ~st].mean()) if (fit & ~st).any() else 0.0


def test_m7_label_training_raises_alpha_in_cheap_wins_world(monkeypatch):
    inp, y = _cond()
    assert SY.label_freq(inp, y) >= 0.55
    from scipy.optimize import minimize
    S0 = inp["X"][-600:, 1] <= 0
    h0, r0 = inp["h"][-600:][S0], (y / inp["fa"])[-600:][S0]
    one = np.ones((len(h0), 1))
    w_ok = OM.fit(one, h0, r0, 0.0)
    w_lab = minimize(lambda w: _label_obj(w, one, h0, r0, 0.0), np.zeros(1), jac=True, method="L-BFGS-B").x
    assert OM.alpha(w_ok, np.ones((1, 1)))[0] < 0.25 < 0.5 < OM.alpha(w_lab, np.ones((1, 1)))[0]


def test_m7_walk_level_mutant_vs_gate(monkeypatch):
    inp, y = _cond()
    honest = _a0(inp, y)
    assert honest <= 0.25
    monkeypatch.setattr(OM, "obj", _label_obj)
    mut = _a0(inp, y)
    print("a0 honest %.3f, mutant %.3f" % (honest, mut))
    assert mut > 0.25, "мутант M7 прошёл бы гейт G7(г): α(S0) %.3f" % mut
