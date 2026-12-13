"""W13-GT, тестировщик: `wgt_run`, изоляция и реальные данные (только чтение) — гейты P4, P12, R2. Реальная RV читается лишь в `inputs_real` (ветка dl = `rck` побитно); сигнал «g» на ней — только после регистрации,
которой нет: тесты подменяют `REG.require` отказом и проверяют, что ни `inputs_real`, ни `allow_real_g`, ни `pass_` не вызваны и ничего не записано. Выход `data/regen/harj_struct/W13/GT` не создаётся (пути — tmp)."""
import ast
import hashlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import s18_wgt_helpers as H

K, RUN, P, CH = H.K, H.RUN, H.P, H.CH


@pytest.fixture(autouse=True)
def _flag_and_artifacts():
    yield
    assert K.ALLOW_REAL_G[0] is False and not H.real_artifacts(), "флаг g на реальной RV поднят или созданы боевые артефакты: %s" % H.real_artifacts()


def registered() -> bool:
    from models_v2.s18 import w1_reg as REG
    return "W13-GT1" in set(REG._read(REG.TRIALS)["id"])


def _refuse(*a, **kw):
    raise SystemExit("нет в реестре (подложено)")


def _spies(mp, calls):
    for name in ("inputs_real", "allow_real_g", "pass_"):
        orig = getattr(K, name)
        mp.setattr(K, name, lambda *a, _o=orig, _n=name, **kw: calls.append(_n) or _o(*a, **kw))


def test_compute_requires_registration_first_nothing_real_touched(monkeypatch):
    calls = []
    _spies(monkeypatch, calls)
    monkeypatch.setattr(RUN.REG, "require", _refuse)
    with pytest.raises(SystemExit):
        RUN.compute()
    assert calls == [] and K.ALLOW_REAL_G[0] is False


def test_unregistered_real_tree_compute_refuses_with_real_require(monkeypatch):
    """Настоящий `require`: пока W13-GT1 нет в `ALL_TRIALS.csv` — отказ до чтения реальной RV."""
    if registered():
        pytest.skip("W13-GT1 уже зарегистрирована — проверка отказа без реестра неприменима")
    calls = []
    _spies(monkeypatch, calls)
    with pytest.raises(SystemExit):
        RUN.compute()
    assert calls == [] and K.ALLOW_REAL_G[0] is False


def test_write_and_check_without_registration_write_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(RUN, "OUT", tmp_path / "out")
    monkeypatch.setattr(RUN, "FILE", tmp_path / "out" / "W13-GT1.parquet")
    monkeypatch.setattr(RUN.REG, "require", _refuse)
    before = P.snapshot()
    with pytest.raises(SystemExit):
        RUN.write()
    with pytest.raises(SystemExit):
        RUN.check()
    assert not (tmp_path / "out").exists() and P.snapshot() == before


def _stand_in(monkeypatch, seed=93485):
    """Синтетический заменитель `inputs_real` (мир (а), без реальной RV и без реального rck): `compute` после «регистрации» (require подменён) считает цепочку GT и собирает колонки карточки разд. 6."""
    i = H.inp()
    m, c, o = H.world("a", seed)
    rk = pd.DataFrame(dict(pi=c["pi"], X1_R=c["X1"], F=c["F"]))
    real = dict(d=i["d"], tp=i["tp"], Y=m["Y"], B=m["Bt"], C=m["Ct"], s=i["s"], kappa=c["kappa"], on=c["on"], rck=rk)
    monkeypatch.setattr(RUN.REG, "require", lambda *a, **kw: None)
    monkeypatch.setattr(K, "inputs_real", lambda: dict(real, rck=real["rck"].copy()))
    monkeypatch.setattr(K, "ALLOW_REAL_G", [False])      # подмена списка: поднятый `compute` флаг не утекает в соседние тесты (№ 43/52/110)
    return m, c, o, real


def test_compute_standin_columns_chain_and_control_refusal(monkeypatch):
    m, c, o, real = _stand_in(monkeypatch)
    df = RUN.compute()
    assert K.ALLOW_REAL_G[0] is True, "после require разрешено (подмена monkeypatch вернёт False)"
    assert list(df.columns) == ["d", "t_plus", "rv", "B", "C", "kappa", "on", "pi", "pi0", "pi1", "a0", "a1", "eta", "X", "F", "g", "step", "n_new", "pi_ctrl", "F_ctrl"]
    assert len(df) == 2198 == RUN.N and (df["F"].to_numpy() == o["F"]).all() and (df["pi"].to_numpy() == o["pi"]).all()
    assert (df["pi_ctrl"].to_numpy() == c["pi"]).all() and (df["F_ctrl"].to_numpy() == c["F"]).all() and (df["rv"].to_numpy() == m["Y"]).all()
    for k in ("g", "step", "n_new", "pi0", "pi1", "X", "a0", "a1", "eta"):
        assert np.array_equal(df[k].to_numpy(), o[k], equal_nan=True), k
    assert (df["kappa"].to_numpy() == c["kappa"]).all() and (df["on"].to_numpy() == c["on"]).all() and (df["B"].to_numpy() == m["Bt"]).all() and (df["C"].to_numpy() == m["Ct"]).all()
    assert (df["F"] > 0).all() and np.isfinite(df["F"]).all() and df["n_new"].sum() > 2000
    bad_pi = real["rck"].copy()
    bad_pi.loc[1000, "pi"] += 1e-12
    monkeypatch.setattr(K, "inputs_real", lambda: dict(real, rck=bad_pi))
    with pytest.raises(SystemExit):
        RUN.compute()
    bad_f = real["rck"].copy()
    bad_f.loc[1000, "X1_R"] *= 1 + 1e-15
    monkeypatch.setattr(K, "inputs_real", lambda: dict(real, rck=bad_f))
    with pytest.raises(SystemExit):
        RUN.compute()


def test_compute_standin_refuses_nonpositive_F(monkeypatch):
    m, c, o, real = _stand_in(monkeypatch)
    monkeypatch.setattr(K, "pass_", lambda *a, **kw: dict(o, F=np.where(np.arange(len(o["F"])) == 7, -1.0, o["F"])))
    with pytest.raises(SystemExit):
        RUN.compute()


def _df(n=20, seed=93480):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2020-01-01", periods=n).to_numpy("datetime64[ns]")
    return pd.DataFrame(dict(d=d, t_plus=np.append(d[1:], d[-1] + np.timedelta64(1, "D")), rv=rng.uniform(1, 2, n), pi=rng.uniform(0.1, 0.9, n), F=rng.uniform(1, 2, n), x=rng.uniform(0, 1, n)))


def test_write_never_overwrites_with_other_content_exact_comparison(tmp_path, monkeypatch):
    df = _df()
    monkeypatch.setattr(RUN, "OUT", tmp_path / "out")
    monkeypatch.setattr(RUN, "FILE", tmp_path / "out" / "W13-GT1.parquet")
    monkeypatch.setattr(RUN, "compute", lambda: df.copy())
    RUN.write()
    h = hashlib.sha256(RUN.FILE.read_bytes()).hexdigest()
    RUN.write()
    assert hashlib.sha256(RUN.FILE.read_bytes()).hexdigest() == h, "тот же результат — без перезаписи"
    d2 = df.copy()
    d2.loc[7, "x"] = np.nextafter(d2.loc[7, "x"], 2.0)
    monkeypatch.setattr(RUN, "compute", lambda: d2)
    with pytest.raises(SystemExit):
        RUN.write()
    assert hashlib.sha256(RUN.FILE.read_bytes()).hexdigest() == h, "иное содержимое (1 ulp) — отказ, файл цел"
    d3 = df.copy()
    d3.loc[3, "x"] += 1.0
    monkeypatch.setattr(RUN, "compute", lambda: d3)
    with pytest.raises(SystemExit):
        RUN.write()
    assert hashlib.sha256(RUN.FILE.read_bytes()).hexdigest() == h


def _check_env(tmp_path, monkeypatch, n=20):
    base = _df(n)
    rck = pd.DataFrame(dict(d=base["d"], t_plus=base["t_plus"], rv=base["rv"], pi=base["pi"], F=base["F"]))
    p = tmp_path / "rck.parquet"
    rck.to_parquet(p, index=False)
    got = base.assign(F=base["F"], pi_ctrl=base["pi"], F_ctrl=base["F"]).drop(columns="pi")
    monkeypatch.setattr(RUN.K, "RCK", p)
    monkeypatch.setattr(RUN, "OUT", tmp_path / "out")
    monkeypatch.setattr(RUN, "FILE", tmp_path / "out" / "W13-GT1.parquet")
    monkeypatch.setattr(RUN, "N", n)
    monkeypatch.setattr(RUN, "compute", lambda: got.copy())
    return got, rck, p


def test_check_reads_only_and_flags_mismatches(tmp_path, monkeypatch):
    got, rck, p = _check_env(tmp_path, monkeypatch)
    assert RUN.check() == ["нет W13-GT1.parquet"]
    (tmp_path / "out").mkdir()
    got.to_parquet(RUN.FILE, index=False)
    snap = {q.name: q.read_bytes() for q in tmp_path.rglob("*") if q.is_file()}
    assert RUN.check() == []
    assert {q.name: q.read_bytes() for q in tmp_path.rglob("*") if q.is_file()} == snap, "`check` не пишет"
    bad = got.copy()
    bad.loc[4, "F_ctrl"] += 1e-9
    bad.to_parquet(RUN.FILE, index=False)
    assert any("F_ctrl" in x for x in RUN.check())
    bad = got.copy()
    bad.loc[4, "pi_ctrl"] *= 1.0000001
    bad.to_parquet(RUN.FILE, index=False)
    assert any("pi_ctrl" in x for x in RUN.check())
    bad = got.copy()
    bad.loc[2, "F"] = -1.0
    bad.to_parquet(RUN.FILE, index=False)
    assert any("F ≤ 0" in x for x in RUN.check())
    bad = got.copy()
    bad.loc[1, "rv"] += 1e-9
    bad.to_parquet(RUN.FILE, index=False)
    assert any("rv" in x for x in RUN.check())


def test_check_reports_wrong_n_instead_of_crashing(tmp_path, monkeypatch):
    got, rck, p = _check_env(tmp_path, monkeypatch)
    (tmp_path / "out").mkdir()
    got.iloc[:-1].to_parquet(RUN.FILE, index=False)
    assert any("n = " in x for x in RUN.check())


# ---- реальные данные: только чтение ----
def test_nest_real_dl_branch_equals_rck_bitwise_and_g_is_refused_on_real_rv():
    from models_v2.s15 import de_e1_state as E1
    r = K.inputs_real()
    rk = r["rck"]
    assert isinstance(r["Y"], K.RealRV) and len(r["d"]) == 2198
    c = E1.run(np.asarray(r["Y"]), r["B"], r["C"], r["s"], r["d"], r["tp"])
    o = K.pass_(r["Y"], r["B"], r["C"], r["s"], r["d"], r["tp"], r["kappa"], r["on"], c["eta"], c["a0"], c["a1"], "dl")
    for a, name in ((o["pi"], "pi"), (o["X"], "X1_R"), (o["F"], "F")):
        assert (a == rk[name].to_numpy()).all(), name
    assert (o["F"] == rk["F"].to_numpy()).all()
    with pytest.raises(SystemExit):
        K.pass_(r["Y"], r["B"], r["C"], r["s"], r["d"], r["tp"], r["kappa"], r["on"], c["eta"], c["a0"], c["a1"], "g")
    assert K.ALLOW_REAL_G[0] is False


def test_real_kappa_and_on_match_card_452_dates_and_formula():
    r = K.inputs_real()
    rk, on = r["rck"], r["on"]
    assert int(on.sum()) == 452
    X1, F, beta = rk["X1_R"].to_numpy(), rk["F"].to_numpy(), rk["beta_gap"].to_numpy()
    assert (F[on] == (X1 * np.exp(beta))[on]).all() and (F[~on] == X1[~on]).all()
    assert (F[on] != X1[on]).all() and (r["kappa"][~on] == 0).all() and (r["kappa"][on] == beta[on]).all()
    assert (r["on"] == ((r["gap"] == 1) & rk["refit_date"].notna().to_numpy())).all()


def test_inputs_real_refuses_when_rck_calendar_or_rv_differ_by_one_ulp(tmp_path, monkeypatch):
    real = pd.read_parquet(K.RCK)
    p = tmp_path / "rck.parquet"
    a = real.copy()
    a.loc[100, "rv"] = np.nextafter(a.loc[100, "rv"], 1e9)
    a.to_parquet(p, index=False)
    monkeypatch.setattr(K, "RCK", p)
    with pytest.raises(SystemExit):
        K.inputs_real()
    b = real.copy()
    b.loc[50, "t_plus"] = b.loc[50, "t_plus"] + pd.Timedelta(days=1)
    b.to_parquet(p, index=False)
    with pytest.raises(SystemExit):
        K.inputs_real()
    c = real.copy()
    c["d"] = pd.to_datetime(c["d"]) + pd.Timedelta(days=1)
    c.to_parquet(p, index=False)
    with pytest.raises(SystemExit):
        K.inputs_real()
    with pytest.raises(SystemExit):
        K.inputs_syn()


def test_pre_modes_never_complete_g_on_real_rv_only_the_sentinel_is_refused(monkeypatch):
    log = []
    orig = K.pass_

    def spy(Y, *a, **kw):
        sig = a[-1] if a and isinstance(a[-1], str) else kw.get("signal", "g")
        real = isinstance(Y, K.RealRV)
        try:
            out = orig(Y, *a, **kw)
        except SystemExit:
            log.append((sig, real, False))
            raise
        log.append((sig, real, True))
        return out
    monkeypatch.setattr(K, "pass_", spy)
    before = P.snapshot()
    assert P.CHECKS["nest"]() == [] and P.CHECKS["iso"]() == []
    assert P.snapshot() == before
    assert not [x for x in log if x[0] == "g" and x[1] and x[2]], "сигнал g на реальной RV завершён"
    assert [x for x in log if x[0] == "g" and x[1]] == [("g", True, False)], "ровно один сторожевой отказ"
    assert [x for x in log if x[1]] == [("dl", True, True), ("g", True, False)]


def _tree(name):
    return ast.parse(H.modpath(name).read_text(encoding="utf-8"))


def _calls_in(tree, names):
    out = []
    for f in ast.walk(tree):
        if isinstance(f, ast.FunctionDef):
            for n in ast.walk(f):
                if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) in names:
                    out.append(f.name)
    return sorted(set(out))


def test_static_isolation_require_first_allow_only_in_compute_inputs_real_only_nest():
    run = _tree("run")
    comp = next(f for f in ast.walk(run) if isinstance(f, ast.FunctionDef) and f.name == "compute")
    body = [b for b in comp.body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))]
    first = body[0]
    assert isinstance(first, ast.Expr) and getattr(first.value.func, "attr", "") == "require" and first.value.args[0].value == "GT" and first.value.args[1].id == "ID"
    assert RUN.ID == "W13-GT1"
    assert _calls_in(run, ("allow_real_g",)) == ["compute"]
    for m in ("core", "syn", "chk", "pre"):
        assert _calls_in(_tree(m), ("allow_real_g",)) == [], m
    assert _calls_in(_tree("pre"), ("inputs_real",)) == ["k_nest"] and _calls_in(_tree("chk"), ("inputs_real",)) == [] and _calls_in(_tree("syn"), ("inputs_real",)) == []
    inputs_pos = next(i for i, b in enumerate(body) if any(isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "inputs_real" for n in ast.walk(b)))
    allow_pos = next(i for i, b in enumerate(body) if any(isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "allow_real_g" for n in ast.walk(b)))
    assert 0 == body.index(first) < allow_pos <= inputs_pos, "порядок: require → allow_real_g → inputs_real"


@pytest.mark.parametrize("mod", ["chk", "run"])
def test_cli_main_guard_executes_and_usage_is_nonzero_without_arguments(mod):
    tree = _tree(mod)
    assert any(isinstance(n, ast.If) and "__main__" in ast.unparse(n.test) for n in tree.body), "нет if __name__ == '__main__' (№ 187)"
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.wgt_%s" % mod], cwd=str(H.ROOT), capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and ("wgt_chk" in r.stdout + r.stderr or "укажите" in r.stdout + r.stderr), (r.returncode, r.stdout[-200:], r.stderr[-200:])


def test_team_scan_gt_is_clean_and_run_check_cli_refuses_without_registration():
    from models_v2.s18 import w1_guard as GU
    assert GU.team_scan("GT") == []
    if registered():
        pytest.skip("уже зарегистрирована")
    before = P.snapshot()
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.wgt_run", "--check"], cwd=str(H.ROOT), capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and P.snapshot() == before and not (H.REAL_OUT).exists()
