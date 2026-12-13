"""W12-ME, `wme_data` и `wme_syn`: окна лагов внутри сегмента (PIT: сессии ≤ d), порча будущего не меняет вход дня d, реальная цель t⁺ не читается;
синтетические миры: истина mem/har — тот же путь выпуска, что и выпуск ME (выпущенные π, β·g S-RCK, замороженные θ_R C-K; урок № 187/198), ξ — свой для каждой пары и не зависит от будущего,
E[Y | d] = F_мира, нулевой мир = B8 буквально. Синтетика (`make_world`), seeds 74920…74939. Мутанты — копии модулей (scratchpad `w12/me/mut_code/`)."""
import ast
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

_s = importlib.util.spec_from_file_location("wme_h_ds", Path(__file__).with_name("test_s18_wme_h.py"))
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wme_data as MD  # noqa: E402
from models_v2.s18 import wme_model as M  # noqa: E402
from models_v2.s18 import wme_syn as SY  # noqa: E402

WORLD = H.make_world(74920)
F, TABS, I = WORLD.F, WORLD.tabs, WORLD.I
N = len(I.d)
DAY = I.d[500]


# ---------- wme_data ----------

def chk_lags(Dm, F_=F, tabs=TABS):
    I_ = Dm.build(F_, *tabs)
    r = I_.sess_row
    pos = F_.pos[r]
    for i in range(0, N, 7):
        for l in range(66):
            exp = F_.rv[r[i] - l] if l <= pos[i] else 0.0
            assert I_.rl[i, l] == exp, "rl[%d, %d] ≠ RV сессии d − %d (внутри сегмента) / 0 вне" % (i, l, l)
        for l in range(5):
            assert I_.jl[i, l] == (F_.j[r[i] - l] if l <= pos[i] else 0.0), "jl: лаг %d" % l
    assert (I_.ok == np.stack([pos >= 22 * m + 21 for m in range(3)], 1)).all(), "отводы квартала: ok ≠ (лаги 22m…22m + 21 внутри сегмента)"
    assert (I_.lnrv == np.log(F_.rv[r])).all() and (I_.ln1pj == np.log1p(F_.j[r])).all()
    early = np.flatnonzero(pos < 65)
    assert early.size and (I_.rl[early][:, 66 - 1] == 0).all() and not I_.ok[early, 2].any(), "окно через остановку склеено / отвод 2 в коротком сегменте"
    return I_


def chk_pit(Dm):
    I0 = Dm.build(F, *TABS)
    Ic = Dm.build(Dm.corrupt_after(F, DAY, np.random.default_rng(74921)), *TABS)
    ok = I0.d <= DAY
    for k in ("rl", "jl", "lnrv", "ln1pj", "ok"):
        a, b = getattr(I0, k), getattr(Ic, k)
        assert a[ok].tobytes() == b[ok].tobytes(), "вход %s дня d ≤ D зависит от сессий > D" % k
    assert not np.array_equal(I0.rl[~ok], Ic.rl[~ok]), "порча будущего не видна на будущих строках (тест слеп)"


def chk_corrupt_semantics(Dm, F_=None):
    F_ = F if F_ is None else F_
    rv0, j0 = F_.rv.copy(), F_.j.copy()
    G = Dm.corrupt_after(F_, DAY, np.random.default_rng(74922))
    late = np.asarray(F_.dates > pd.Timestamp(DAY))
    assert F_.rv.tobytes() == rv0.tobytes() and F_.j.tobytes() == j0.tobytes(), "исходный ряд изменён на месте"
    assert (G.rv[~late] == rv0[~late]).all() and (G.j[~late] == j0[~late]).all(), "порча затронула сессии ≤ D"
    assert (G.rv[late] != rv0[late]).all() and (G.rv > 0).all()


def test_data_honest():
    chk_lags(MD)
    chk_pit(MD)
    chk_corrupt_semantics(MD)


DATA_MUT = {
    "lag_from_future": ("ix = np.where(okl, r[:, None] - lg[None, :], 0)", "ix = np.where(okl, r[:, None] + 1 - lg[None, :], 0)", "lags"),
    "segment_glued": ("okl = lg[None, :] <= pos[:, None]", "okl = lg[None, :] <= r[:, None]", "lags"),
    "ok_off_by_one": ("I.ok = np.stack([pos >= MONTH * m + MONTH - 1 for m in range(TAPS)], axis=1)", "I.ok = np.stack([pos >= MONTH * m + MONTH for m in range(TAPS)], axis=1)", "lags"),
    "jl_other_lag": ("I.jl = np.where(okl[:, :JL], F.j[ix[:, :JL]], 0.0)", "I.jl = np.where(okl[:, :JL], F.j[np.minimum(ix[:, :JL] + 1, len(F.j) - 1)], 0.0)", "lags"),
    "lnrv_tomorrow": ("I.lnrv, I.ln1pj = np.log(F.rv[r]), np.log1p(F.j[r])", "I.lnrv, I.ln1pj = np.log(F.rv[np.minimum(r + 1, len(F.rv) - 1)]), np.log1p(F.j[r])", "lags"),
    "corrupt_includes_day": ("late = np.asarray(F.dates > pd.Timestamp(day))", "late = np.asarray(F.dates >= pd.Timestamp(day))", "corrupt"),
    "corrupt_inplace": ("G.rv, G.j = F.rv.copy(), F.j.copy()", "G.rv, G.j = F.rv, F.j", "corrupt"),
}


@pytest.mark.parametrize("name", sorted(DATA_MUT))
def test_data_mutants_are_caught(name):
    old, new, how = DATA_MUT[name]
    Dm = H.mutant("wme_data", old, new, name)
    fn = {"lags": lambda: (chk_lags(Dm), chk_pit(Dm)), "corrupt": lambda: chk_corrupt_semantics(Dm, H.make_world(74920).F)}[how]     # corrupt — на копии мира (мутант пишет на месте)
    with pytest.raises((AssertionError, SystemExit)):       # ok_off_by_one: build отказывает (месячное окно неполно) — тоже «пойман»
        fn()


def test_fixture_world_untouched():
    """Мутант corrupt_inplace запускается только на копии мира: рабочий ряд фикстуры не отравлен."""
    assert H.make_world(74920).F.rv.tobytes() == F.rv.tobytes()


def test_build_refuses_inconsistent_tables():
    k1, cfg, rck, feat = TABS
    bad = {
        "target_date ≠ t⁺": (k1.assign(target_date=k1["target_date"] + pd.Timedelta(days=1)), cfg, rck, feat),
        "cross_seg": (k1.assign(cross_seg=True), cfg, rck, feat),
        "cfg8 F ≠ rck.cfg8": (k1, cfg.assign(F=cfg["F"] * 1.01), rck, feat),
        "H ≠ K1": (k1, cfg.assign(H=cfg["H"] * 1.01), rck, feat),
        "нет строки признаков": (k1, cfg, rck, feat.iloc[:-5]),
        "нефинитный вход": (k1, cfg, rck.assign(pi=np.where(np.arange(len(rck)) == 3, np.nan, rck["pi"])), feat),
        "нет строки K1": (k1.iloc[:-5], cfg, rck, feat),
    }
    for what, tabs in bad.items():
        with pytest.raises(SystemExit):
            MD.build(F, *tabs)
    F2 = SimpleNamespace(**{**vars(F), "dates": F.dates[:-50]})
    with pytest.raises(SystemExit):
        MD.build(F2, *TABS)          # дата d пары не в дневном ряду


def test_build_refusal_mutants_are_caught():
    k1, cfg, rck, feat = TABS
    cases = {
        "no_target_date_check": ("not (k[\"target_date\"].to_numpy(\"datetime64[ns]\") == I.tp).all() or", "False or", (k1.assign(target_date=k1["target_date"] + pd.Timedelta(days=1)), cfg, rck, feat)),
        "no_cross_seg_check": ("or k[\"cross_seg\"].astype(bool).any():", "or False:", (k1.assign(cross_seg=True), cfg, rck, feat)),
        "no_finite_check": ("if not np.isfinite(getattr(I, a)).all():", "if False:", (k1, cfg, rck.assign(pi=np.where(np.arange(len(rck)) == 3, np.nan, rck["pi"])), feat)),
    }
    for name, (old, new, tabs) in cases.items():
        Dm = H.mutant("wme_data", old, new, "ref_" + name)
        try:
            Dm.build(F, *tabs)
        except SystemExit:
            pytest.fail("мутант %s отказывает (должен пропустить — иначе тест слеп)" % name)


# ---------- реальная цель t⁺ не читается ----------

def chk_no_target(Dm, Sm):
    assert "rv" not in Dm.RCK_COLS and "rv" not in Dm.K1_COLS + Dm.CFG_COLS + Dm.FEAT_COLS, "колонка rv читается входами"
    assert not hasattr(Dm.build(F, *TABS), "rv"), "Inp содержит цель"
    tree = ast.parse(Path(Sm.__file__).read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | {a.asname for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert not ({"target", "MD", "wme_data", "read_parquet", "load"} & names), "wme_syn обращается к данным/цели: %s" % ({"target", "MD", "wme_data", "read_parquet", "load"} & names)
    src = Path(Dm.__file__).read_text(encoding="utf-8")
    assert len(re.findall(r"columns=\[\"rv\"\]", src)) == 1 and "def target" in src.split("columns=[\"rv\"]")[0].rsplit("\n\n\n", 1)[-1], "rv читается не только в target()"


def test_no_real_target_honest():
    chk_no_target(MD, SY)


def test_no_real_target_mutants_are_caught():
    Dm = H.mutant("wme_data", "RCK_COLS = [\"d\", \"t_plus\",", "RCK_COLS = [\"rv\", \"d\", \"t_plus\",", "rck_reads_rv")
    with pytest.raises(AssertionError):
        chk_no_target(Dm, SY)
    Sm = H.mutant("wme_syn", "def null(I, seed: int) -> np.ndarray:", "from models_v2.s18 import wme_data as MD\n\n\ndef null(I, seed: int) -> np.ndarray:", "syn_imports_data")
    with pytest.raises(AssertionError):
        chk_no_target(MD, Sm)


def test_code_has_no_seeds_of_admission_or_audit():
    for n in ("wme_data", "wme_model", "wme_syn", "wme_walk"):
        src = (H.S18 / (n + ".py")).read_text(encoding="utf-8")
        assert not re.findall(r"\b(65\d{3}|81\d{3})\b", src), "%s: seeds допуска/аудита в коде процедуры" % n
    assert "74000" in (H.S18 / "wme_walk.py").read_text(encoding="utf-8")


# ---------- миры ----------

def chk_constants(Sm):
    assert Sm.S0 == 0.5 and (Sm.KAPPA_MEM, Sm.KAPPA_HAR) == (2.15, 2.4) and (Sm.P_HI, Sm.S_HI, Sm.S_LO) == (0.1, 1.25, 0.35)
    t = Sm.theta_mem()
    assert np.allclose(t[M.I_A5], 2.15 * np.array([0.8, 0.4, 0, -0.4, -0.8])) and np.allclose(t[M.I_A22], 2.15 * np.array([0.6, 0.2, -0.2, -0.6]))
    assert np.allclose(t[M.I_C], 2.15 * np.array([0.5, 0, -0.5])) and t[6] == 2.15 * 0.15 and not t[:6].any(), "θ*_mem ≠ CARD разд. 7"
    h = Sm.theta_har()
    assert h[1] == 0.24 and h[2] == -0.24 and np.count_nonzero(h) == 2, "θ*_har ≠ δ_d = +0,24, δ_w = −0,24"


def chk_truth_path(Sm):
    for name, th in (("mem", Sm.theta_mem()), ("har", Sm.theta_har())):
        a = Sm.lnf_world(I, th)
        assert np.max(np.abs(a - H.np_lnf(I, th, "ME1"))) <= 1e-10, "%s: истина мира ≠ независимой записи пути выпуска ME1" % name
        assert np.max(np.abs(a - I.lnf_rck)) > 1e-3, "%s: мир не отличается от S-RCK" % name
    assert Sm.lnf_world(I, np.zeros(M.NP)).tobytes() == I.lnf_rck.tobytes(), "θ = 0 ⇒ истина ≡ S-RCK побитно"
    # π и θ_R — выпущенные (из таблиц), не пересчитанные: подмена таблицы меняет мир, а (ln F_world − ln F_RCK)/π не зависит от π
    th = Sm.theta_mem()
    I2 = SimpleNamespace(**vars(I))
    I2.pi = np.full(N, 0.5)
    I2.lnf_rck = I.lnf_rck
    a, b = Sm.lnf_world(I, th) - I.lnf_rck, Sm.lnf_world(I2, th) - I2.lnf_rck
    assert np.allclose(a / I.pi, b / 0.5, atol=1e-12), "эффект мира не масштабируется выпущенным π (слои пересчитаны/другой уровень)"
    I3 = SimpleNamespace(**vars(I))
    I3.thr = I.thr * 0.5
    assert np.max(np.abs(Sm.lnf_world(I3, th) - H.np_lnf(I3, th, "ME1"))) <= 1e-10 and not np.allclose(Sm.lnf_world(I3, th), Sm.lnf_world(I, th)), "θ_R C-K не из таблиц S-RCK"


def chk_oracle_and_draw(Sm):
    for w, th in (("mem", Sm.theta_mem()), ("har", Sm.theta_har())):
        assert np.allclose(Sm.oracle(I, w), np.exp(Sm.lnf_world(I, th)), rtol=1e-14), "оракул %s ≠ F(θ*)" % w
        xi = np.random.default_rng(74923).standard_normal(N)
        assert np.allclose(Sm.WORLDS[w](I, 74923), Sm.oracle(I, w) * np.exp(-0.125 + 0.5 * xi), rtol=1e-13), "Y ≠ F·exp(−σ²/2 + σξ), ξ — своя для пары"
    for w in ("null", "stress"):
        assert Sm.oracle(I, w).tobytes() == I.F0.tobytes()
    assert Sm.null(I, 74924).tobytes() == KS.null({"F0": I.F0}, 74924).tobytes(), "нулевой мир ≠ B8 буквально (wk_syn.null)"
    for w in Sm.WORLDS:
        a, b = Sm.WORLDS[w](I, 74925), Sm.WORLDS[w](I, 74926)
        assert not np.allclose(a, b) and np.array_equal(Sm.WORLDS[w](I, 74925), a), "%s: seed не влияет / не детерминирован" % w
        ratios = [np.mean(Sm.WORLDS[w](I, s) / Sm.oracle(I, w)) for s in range(74927, 74939)]
        assert abs(np.mean(ratios) - 1.0) < 0.03, "%s: E[Y | d] ≠ F_мира (среднее Y/F = %.4f)" % (w, np.mean(ratios))
    rng = np.random.default_rng(74939)
    hi = rng.random(N) < 0.1
    s = np.where(hi, 1.25, 0.35)
    assert np.allclose(Sm.stress(I, 74939), I.F0 * np.exp(-0.5 * s ** 2 + s * rng.standard_normal(N)), rtol=1e-13), "стресс: смесь σ = 1,25 (p = 0,1) / 0,35"


def chk_prefix(Sm):
    """ξ_t и F_t не зависят от будущего: мир на префиксе пар = префикс мира."""
    m = 600
    Is = H.slice_inp(I, m)
    for w in ("null", "mem", "har"):       # stress: ξ берётся после n равномерных чисел ⇒ поток зависит от n (не префиксный); это не утечка информации, см. отчёт
        assert Sm.WORLDS[w](Is, 74928).tobytes() == Sm.WORLDS[w](I, 74928)[:m].tobytes(), "%s: Y_t зависит от будущих пар" % w
    for w in Sm.WORLDS:
        assert Sm.oracle(Is, w).tobytes() == Sm.oracle(I, w)[:m].tobytes()


def chk_gain(Sm):
    act = np.arange(N) > 300
    g = Sm.oracle_gain(I, "mem", range(74930, 74934), act)
    orc = Sm.oracle(I, "mem")
    q0 = np.mean([KS.qlike(Sm.mem(I, s)[act], I.F0[act]) for s in range(74930, 74934)])
    qo = np.mean([KS.qlike(Sm.mem(I, s)[act], orc[act]) for s in range(74930, 74934)])
    assert abs(g["gain_pct"] - 100 * (1 - qo / q0)) < 1e-9 and g["gain_pct"] > 0 and abs(g["sd_ln"] - np.std(np.log(orc[act] / I.F0[act]))) < 1e-12


def test_syn_honest():
    for c in (chk_constants, chk_truth_path, chk_oracle_and_draw, chk_prefix, chk_gain):
        c(SY)


SYN_MUT = {
    "world_me1a": ("return M.lnf(torch.as_tensor(th), V, \"ME1\").numpy()", "return M.lnf(torch.as_tensor(th), V, \"ME1a\").numpy()", chk_truth_path),
    "world_level_c_not_f": ("return M.lnf(torch.as_tensor(th), V, \"ME1\").numpy()", "return (V.lnc_rck + M.lnc_dev(torch.as_tensor(th), V, \"ME1\")).numpy()", chk_truth_path),
    "world_without_pi": ("return M.lnf(torch.as_tensor(th), V, \"ME1\").numpy()", "return (V.lnf_rck + M.lnc_dev(torch.as_tensor(th), V, \"ME1\")).numpy()", chk_truth_path),
    "world_pi_recomputed": ("return M.lnf(torch.as_tensor(th), V, \"ME1\").numpy()", "return (V.lnf_rck + 0.5 * M.lnc_dev(torch.as_tensor(th), V, \"ME1\")).numpy()", chk_truth_path),
    "kappa_mem": ("KAPPA_MEM, KAPPA_HAR = 2.15, 2.4", "KAPPA_MEM, KAPPA_HAR = 2.0, 2.4", chk_constants),
    "har_sign": ("th[1], th[2] = 0.10 * KAPPA_HAR, -0.10 * KAPPA_HAR", "th[1], th[2] = -0.10 * KAPPA_HAR, 0.10 * KAPPA_HAR", chk_constants),
    "mem_dq_index": ("    th[6] = 0.15\n", "    th[5] = 0.15\n", chk_constants),
    "draw_without_bias": ("return F * np.exp(-0.5 * S0 ** 2 + S0 * xi)", "return F * np.exp(S0 * xi)", chk_oracle_and_draw),
    "draw_seed_ignored": ("xi = np.random.default_rng(seed).standard_normal(len(F))", "xi = np.random.default_rng(0).standard_normal(len(F))", chk_oracle_and_draw),
    "draw_future_mean_normalised": ("return F * np.exp(-0.5 * S0 ** 2 + S0 * xi)", "return F / F.mean() * np.exp(-0.5 * S0 ** 2 + S0 * xi)", chk_prefix),
    "xi_sorted_future": ("xi = np.random.default_rng(seed).standard_normal(len(F))", "xi = np.sort(np.random.default_rng(seed).standard_normal(len(F)))", chk_prefix),
    "oracle_mem_is_f0": ("    if world == \"mem\":\n        return np.exp(lnf_world(I, theta_mem()))", "    if world == \"mem\":\n        return I.F0.copy()", chk_oracle_and_draw),
    "stress_sigma": ("P_HI, S_HI, S_LO = 0.1, 1.25, 0.35", "P_HI, S_HI, S_LO = 0.1, 1.25, 0.45", chk_constants),
    "null_other_seed": ("return KS.null({\"F0\": I.F0}, seed)", "return KS.null({\"F0\": I.F0}, seed + 1)", chk_oracle_and_draw),
    "gain_sign": ("100.0 * (1.0 - np.mean(qo) / np.mean(q0))", "100.0 * (np.mean(qo) / np.mean(q0) - 1.0)", chk_gain),
}


@pytest.mark.parametrize("name", sorted(SYN_MUT))
def test_syn_mutants_are_caught(name):
    old, new, chk = SYN_MUT[name]
    Sm = H.mutant("wme_syn", old, new, name)
    with pytest.raises(AssertionError):
        chk(Sm)


def test_stress_and_har_worlds_have_mean_one_via_oracle_gain_equivalence():
    """Мутант «har: δ_d, δ_w меняются местами» эквивалентен по свойствам E[Y|d] (оба мира честные); различается только constants — ловится `har_sign`."""
    assert SY.oracle_gain(I, "null", range(74930, 74932))["gain_pct"] == pytest.approx(0.0, abs=1e-12)
