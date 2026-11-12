"""S-T-WALK (Ж-262), тестировщик: проверки на боевых входах, только чтение (`rck.parquet`, окно M, 𝓜_R). Признаки T — синтетические по схеме разд. 3 (feat_t.parquet не читается); RV пар не обучается (δ на реальной RV до регистрации не считается).
Н1 (δ ≡ 0 ⇒ C_T, X1_T, F_T = rck.C, rck.X1_R, rck.F побитно, 5 рядов), Н2 (C_R из θ_R = rck.C на активных днях), заморозка θ_R, T-M6 на реальных датах, --check* только читают (T-M11)."""
import torch  # noqa: I001

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_walk as RW
from models_v2.s18 import t_model as TM
from models_v2.s18 import t_walk as TW
from models_v2.s18 import t_walk_chk as K
import test_s18_t_walk_h as WH

THETA = list(CM.NAMES["CK"])


@pytest.fixture(scope="module")
def base():
    return TW.base_inputs()


@pytest.fixture(scope="module")
def feat(base):
    x, rng = base[0], np.random.default_rng(3)
    d = pd.DatetimeIndex(x["d"])
    f = pd.DataFrame(index=d)
    for s in ("", "_p", "_s"):
        f["sL" + s], f["zL" + s] = rng.uniform(0.01, 0.2, len(d)), rng.normal(0.0, 0.7, len(d))
    f["sL_bar"] = 0.1
    return f


def zero_parts(ctx, form, fm=None):
    fm, c0 = fm or TW.fit_month, ctx.rck["C"].to_numpy(float)
    return [(a, b, fm(ctx, form, np.arange(0), ctx.dp[a:b], c0[a:b])) for a, b in RW.month_bounds(ctx)]


@pytest.mark.parametrize("var", list(TW.IDS))
def test_nest_h1_delta_zero_gives_rck_bitwise_for_c_x1_f_and_frozen_theta(base, feat, var):
    ctx, rck = TW.make_ctx(var, feat), base[3]
    df = TW.assemble(var, ctx, zero_parts(ctx, TM.SRC[var][0]))
    assert len(df) == 2198
    for k in ("d", "t_plus", "rv"):
        assert np.array_equal(df[k].to_numpy(), rck[k].to_numpy())
    for k in ("C", "X1_R", "F", "F_fr", "pi", "beta_gap"):
        assert np.array_equal(df[k].to_numpy(), rck[k].to_numpy()), k
    assert np.array_equal(df[THETA].to_numpy(), rck[THETA].to_numpy())           # θ_R заморожен: колонки = rck побитно
    nm = ("theta0", "theta1") if TM.SRC[var][0] == "DT" else ("delta0", "delta1")
    assert (df[list(nm)] == 0).all().all() and {"sL", "zL"} <= set(df.columns)


def test_nest_h2_c_r_from_theta_r_equals_rck_c_on_active_days_bitwise(base):
    x, _, Dc, rck, _, (mr, ep) = base
    cr = np.exp(torch.log(torch.as_tensor(x["C"].to_numpy(float) * mr)).numpy())
    on = rck["lam"].to_numpy(float) > 0
    assert on.sum() > 1000 and np.array_equal(cr[on], rck["C"].to_numpy(float)[on])


def test_frozen_parts_equal_per_row_forward_on_every_day_of_real_window(base):
    """𝓜_R, η_p каждой пары — θ_R её строки (класс № 179): независимый построчный расчёт по `cm_model.forward`; θ месяца D дало бы другое на днях, где θ менялся."""
    x, _, Dc, rck, _, (mr, ep) = base
    th = rck[THETA].to_numpy(float)
    n_diff = 0
    for j in range(len(x)):
        V, v = Dc.view(np.array([j])), torch.as_tensor(th[j])
        assert mr[j] == CM.forward(v, V, "CK")["M"].numpy()[0]
        assert abs(ep[j] - float(v[1] * V.xp[0] + v[3] + v[5] * V.zp[0])) < 1e-12
    first = np.flatnonzero(th.any(axis=1))[0]
    other = np.tile(th[-1], (len(th), 1))
    n_diff = int((th != other).any(axis=1)[first:].sum())
    assert n_diff > 100


def test_m6_recomputed_c_instead_of_copy_differs_from_rck_c_on_real_dates(base, feat):
    """T-M6 на реальных датах: пересчёт exp(ln(cfg8·𝓜_R)) вместо копии rck.C (λ* = 0 / до включения: θ_R = 0 ⇒ rck.C = cfg8) отличается на ulp в десятках дат."""
    ctx = TW.make_ctx("rckt", feat)

    def mut(c, form, P, days, c0):
        out = TW.fit_month(c, form, P, days, c0)
        out["C"] = np.exp(TM.predict_lnc([np.zeros(TM.NP[form])], c.view(days), form))
        return out
    df = TW.assemble("rckt", ctx, zero_parts(ctx, "T", mut))
    assert int((df["C"].to_numpy() != base_c(ctx)).sum()) >= 10


def base_c(ctx):
    return ctx.rck["C"].to_numpy(float)


def _tree(d):
    return K.tree(d)


@pytest.mark.parametrize("name", ["check_nest", "check_frozen", "check_grad"])
def test_check_commands_read_only_and_honest_result_is_empty(tmp_path, monkeypatch, name):
    for v in ("rckt.parquet",):
        (tmp_path / v).write_bytes(TW.RCK.read_bytes())
    monkeypatch.setattr(TW, "T_DIR", tmp_path)
    monkeypatch.setattr(K, "feat", lambda: _synth_feat())
    h0 = _tree(tmp_path)
    assert getattr(K, name)() == []
    assert _tree(tmp_path) == h0 and len(h0) == 1


def _synth_feat():
    x = TW.base_inputs()[0]
    rng, f = np.random.default_rng(3), pd.DataFrame(index=pd.DatetimeIndex(x["d"]))
    for s in ("", "_p", "_s"):
        f["sL" + s], f["zL" + s] = rng.uniform(0.01, 0.2, len(f)), rng.normal(0.0, 0.7, len(f))
    f["sL_bar"] = 0.1
    return f


def test_pending_gates_refuse_without_runs_and_write_nothing(tmp_path, monkeypatch):
    """До регистрации: `--check-pit` на реальном отказывается (SystemExit), `--check` помечает pending по каждому из 5 выходов; ничего не пишется."""
    monkeypatch.setattr(TW, "T_DIR", tmp_path)
    with pytest.raises(SystemExit):
        K.check_pit()
    bad = K.check()
    assert len(bad) == 5 and all("pending" in s for s in bad) and list(tmp_path.iterdir()) == []
