"""W12-RK, боевой `wrk_walk.walk` на синтетике: PIT всего пути (данные → φ̃ → обучение Σ и перехода → состояние → k_T → выпуск), «закрыто + 1» отказан, независимое восстановление F из сохранённых параметров
(`recon`: без wrk_model и без оптимизации), строение рядов (abl: Σ постоянна; ctrl: одна мера, γ ≡ 0; diag: без ½P⁻), включение, детерминизм, аффинная инвариантность φ.
Месяцы выбираются из реального календаря (активных 75); проход ограничен выбранными месяцами. Seeds 82500, 82501 (`test_s18_wrk_ver.py`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import test_s18_wrk_ver as V
from models_v2.s18 import r_loss as RL
from models_v2.s18 import wrk_model as KM
from models_v2.s18 import wrk_walk as WW

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
VS = tuple(WW.VARS)


def test_pit_whole_path_all_four_series(monkeypatch):
    """Порча меры, φ, RV дней t⁺ > d* и F_A дней d > d* (d* — середина месяца и день переоценки D = d*) не меняет ни одну строку ≤ d* у rk1, rk1a, rk1c, rk1d; пара пула с t⁺ = D меняет прогноз."""
    V.pit_check(WW, V.world("pos", V.S["pos"]), V.sel(10, 40), monkeypatch, vs=VS, seed=82510)


def test_closed_plus_one_and_nonprefix_pool_refused(monkeypatch):
    Ds = V.world("pos", V.S["pos"])
    V.restrict(monkeypatch, WW, V.sel(12))
    plus1 = lambda a: np.append(RL.pool_of("CK", None, Ds["x"], a), a)  # noqa: E731
    V.expect_refuse(lambda: WW.walk(Ds, ("rk1",), pool=plus1), "«закрыто + 1»: пул с парой t⁺ > D")
    V.expect_refuse(lambda: WW.walk(Ds, ("rk1",), pool=lambda a: RL.pool_of("CK", None, Ds["x"], a)[::-1]), "пул не префикс цепочки")
    V.expect_refuse(lambda: WW.walk(Ds, ("rk1",), pool=lambda a: np.arange(5, a)), "пул не с начала цепочки")
    WW.walk(Ds, ("rk1",))      # честный пул (t⁺ = D допустима) — не отказан


@pytest.fixture(scope="module")
def pos_walk():
    mp = pytest.MonkeyPatch()
    try:
        Ds = V.world("pos", V.S["pos2"])
        V.restrict(mp, WW, V.sel(5, 30, 60))
        W = WW.walk(Ds, VS)
        dfs = {v: WW.assemble(Ds, v, p) for v, p in W.items()}
    finally:
        mp.undo()
    return Ds, W, dfs


@pytest.mark.parametrize("var", VS)
def test_F_equals_independent_reconstruction(pos_walk, var):
    """F месяца = exp(f + m⁻ + ½P⁻ + k_T), собранное независимо по сохранённым параметрам месяца, φ̃ по пулу, своему фильтру и k_T по закрытым парам пула."""
    Ds, W, dfs = pos_walk
    rec = V.recon(Ds, dfs[var], var)
    assert len(rec) == 3
    for a, (_, b, F) in rec.items():
        got = dfs[var]["F"].to_numpy()[a:b]
        assert np.allclose(got, F, rtol=1e-8, atol=0.0), "%s: F месяца ≠ независимому восстановлению (max отн. %.1e)" % (var, np.max(np.abs(got / F - 1)))


def test_abl_constant_sigma_main_conditional(pos_walk):
    Ds, W, dfs = pos_walk
    for a, b, r in W["rk1a"]:
        assert (r["p"][12:18] == 0).all() and (r["p"][9:12] == r["p"][:9][6:9]).all(), "abl: Σ не постоянна (w ≠ 0) или l ≠ l основы"
        assert r["obj"] != r["obj"], "abl не должен проходить Σ-подгонку"
    ws = [r["p"][12:18] for _, _, r in W["rk1"]]
    assert all(np.abs(w).max() > 1e-4 for w in ws), "main: наклоны Σ нулевые — механизма нет"
    for (a, b, r1), (_, _, ra) in zip(W["rk1"], W["rk1a"]):
        assert np.array_equal(r1["p"][:9], ra["p"][:9]), "основа θ_E у main ≠ у abl (должна быть заморожена от abl)"
        assert r1["lnF"].tobytes() != ra["lnF"].tobytes()


def test_diag_is_main_without_half_P(pos_walk):
    Ds, W, dfs = pos_walk
    for (a, b, r1), (_, _, rd) in zip(W["rk1"], W["rk1d"]):
        assert np.array_equal(r1["p"], rd["p"]), "diag: параметры ≠ параметрам main"
        kd = r1["lnF"] - rd["lnF"] - 0.5 * r1["Pp"]
        assert np.ptp(kd) <= 1e-12 and np.ptp(r1["Pp"]) > 1e-6, "diag ≠ main − ½P⁻ + const (или P⁻ не меняется — проверка слепа)"
        assert abs(kd[0] - (r1["k"] - rd["k"])) <= 1e-12


def test_ctrl_one_measure_gamma_zero(pos_walk):
    Ds, W, dfs = pos_walk
    for a, b, r in W["rk1c"]:
        p = r["p"]
        assert np.isfinite(p[:4]).all() and np.isnan(p[4:9]).all() and np.isfinite(p[9:12]).all() and np.isnan(p[12:]).all(), "ctrl: p0…p3 + p9…p11 и только они"
        assert np.array_equal(r["wrv"], r["kc"]), "ctrl: вес меры RV ≠ доле общего сдвига (одна мера)"
    e = KM.unpack_econ(W["rk1c"][0][2]["p"][:4], 1)
    assert e["ga"] == 0.0 and (e["a2"], e["b2"]) == (0.0, 1.0)


def test_inactive_before_inclusion_is_FA_bitwise(monkeypatch):
    Ds = V.world("pos", V.S["pos2"])
    V.restrict(monkeypatch, WW, V.sel(0))
    small = lambda a: np.arange(100)  # noqa: E731  пул < 630 пар
    W = WW.walk(Ds, VS, pool=small)
    for v in VS:
        for a, b, r in W[v]:
            assert not r["active"] and r["lnF"] is None
        df = WW.assemble(Ds, v, W[v])
        assert df["F"].to_numpy().tobytes() == Ds["FA"].tobytes() and not df["active"].any(), "до включения F ≠ F_A побитно"
    W0 = WW.walk(Ds, VS, pool=lambda a: np.array([], int))
    assert all(WW.assemble(Ds, v, p)["F"].to_numpy().tobytes() == Ds["FA"].tobytes() for v, p in W0.items()), "пустой пул: F ≠ F_A"
    assert WW.RW.MIN_POOL == 630
    first = V.act_months()[0][0]
    assert str(pd.Timestamp(Ds["d"][first]).date()) == "2020-08-03" and len(V.act_months()) == 75


def test_main_with_zero_slopes_is_abl_bitwise(monkeypatch):
    """Вложение: w = 0, l = l_abl (Σ-подгонка вернула точку abl) ⇒ ln F main = ln F abl побитно; прогноз diag тогда = main − ½P⁻ + const."""
    Ds = V.world("pos", V.S["pos2"])
    V.restrict(monkeypatch, WW, V.sel(15, 16))
    monkeypatch.setattr(KM, "fit_sig", lambda D, nP, econ, k: dict(psi=KM.psi_const(econ, k), obj=0.0, start=0, vals=[0.0], ok=[True], obj0=0.0, pen=0.0))
    W = WW.walk(Ds, ("rk1", "rk1a"))
    for (a, b, r1), (_, _, ra) in zip(W["rk1"], W["rk1a"]):
        assert r1["lnF"].tobytes() == ra["lnF"].tobytes(), "main при w = 0, l = l_abl ≠ abl побитно"


def test_walk_is_deterministic(monkeypatch):
    Ds = V.world("pos", V.S["pos2"])
    V.restrict(monkeypatch, WW, V.sel(20))
    a = WW.assemble(Ds, "rk1", WW.walk(Ds, ("rk1",))["rk1"])
    b = WW.assemble(Ds, "rk1", WW.walk(Ds, ("rk1",))["rk1"])
    s, e = V.sel(20)[0]
    assert all(a[c].to_numpy().tobytes() == b[c].to_numpy().tobytes() for c in a.columns if c != "refit")      # refit вне выбранных месяцев — np.empty (артефакт ограничения месяцев, не боевой путь)
    assert a["refit"].to_numpy()[s:e].tobytes() == b["refit"].to_numpy()[s:e].tobytes()


def test_phi_affine_transform_does_not_change_forecast(monkeypatch):
    """Признаки Σ не несут уровня и масштаба: φ → 3φ + 7 даёт тот же F (φ̃ — стандартизация по пулу)."""
    Ds = V.world("pos", V.S["pos2"])
    V.restrict(monkeypatch, WW, V.sel(25))
    C = dict(Ds, phi=Ds["phi"] * 3.0 + 7.0)
    a = WW.assemble(Ds, "rk1", WW.walk(Ds, ("rk1",))["rk1"])["F"].to_numpy()
    b = WW.assemble(C, "rk1", WW.walk(C, ("rk1",))["rk1"])["F"].to_numpy()
    assert np.allclose(a, b, rtol=1e-6), "φ-аффинное преобразование меняет прогноз: φ̃ несёт уровень или масштаб"


@pytest.mark.parametrize("var", VS)
def test_diagnostic_columns_equal_independent(pos_walk, var):
    """m_prior, P_prior, w_rv, k_common (разрез разд. 9а) = независимым m⁻, P⁻, весу меры RV и доле общего сдвига."""
    Ds, W, dfs = pos_walk
    df = dfs[var]
    for a, (mp_, Pp_, g1, gc) in V.recon_cols(Ds, df, var).items():
        b = a + len(mp_)
        for col, ref in (("m_prior", mp_), ("P_prior", Pp_), ("w_rv", g1), ("k_common", gc)):
            assert np.allclose(df[col].to_numpy()[a:b], ref, rtol=1e-8, atol=1e-10), "%s: колонка %s ≠ независимому значению" % (var, col)


def test_assemble_columns_and_levels(pos_walk):
    Ds, W, dfs = pos_walk
    df = dfs["rk1"]
    act = df["active"].to_numpy()
    assert (df["F"] > 0).all() and np.isfinite(df["F"]).all() and not df["masked"].any()
    assert df["F"].to_numpy()[~act].tobytes() == Ds["FA"][~act].tobytes()
    assert np.allclose(df["lnA"].to_numpy()[act], np.log(df["F"].to_numpy()[act]) - Ds["f"][act]) and (df["lnA"].to_numpy()[~act] == 0).all()
    assert np.array_equal(df["rv"].to_numpy(), Ds["rv"]) and set(["m_prior", "P_prior", "w_rv", "k_common", "n_pool", "k"]) <= set(df.columns)
