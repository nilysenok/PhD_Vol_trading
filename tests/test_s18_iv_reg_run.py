"""S-IV-RUN (`S_IV_SPEC.md` разд. 11; R.G2), тестировщик: `iv_run.gate` отказывает без допуска / без регистрации / при красном `iv_reg.check` ДО чтения RV (№ 30);
выпуск `run_one`: до включения F = F0 побитно, λ* = 0 ⇒ IV = IVC побитно (вложение); перезапись выхода отказана. Всё через tmp и синтетику; боевые файлы и IV/ не читаются и не пишутся."""
import json

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import iv_reg as REG
from models_v2.s18 import iv_run as RUN
import test_s18_iv_reg as T


def prep(tmp_path, monkeypatch, syn=T.SYN_OK, registered=True):
    t, c, s, d = T.setup(tmp_path, syn=syn)
    if registered:
        T.register(t, c, s, d)
    ev = []
    monkeypatch.setattr(REG, "CKPT", c)
    monkeypatch.setattr(REG, "check", lambda: ev.append("check") or REG.__dict__["_orig_check"](t, d, c))
    monkeypatch.setattr(REG, "require", lambda i: ev.append("require") or REG.__dict__["_orig_require"](i, t))
    return t, c, s, d, ev


@pytest.fixture(autouse=True)
def orig(monkeypatch):
    monkeypatch.setitem(REG.__dict__, "_orig_check", REG.check)
    monkeypatch.setitem(REG.__dict__, "_orig_require", REG.require)


def test_gate_passes_for_honest_registry_and_checks_every_id(tmp_path, monkeypatch):
    t, c, s, d, ev = prep(tmp_path, monkeypatch)
    RUN.gate()
    assert ev.count("check") == 1 and ev.count("require") == 5


def test_gate_refuses_without_admission_even_if_registered(tmp_path, monkeypatch):
    t, c, s, d, ev = prep(tmp_path, monkeypatch, syn=T.SYN_NO)
    with pytest.raises(SystemExit, match="допуск"):
        RUN.gate()


def test_gate_refuses_without_registration(tmp_path, monkeypatch):     # реестр до прогноза (№ 30)
    t, c, s, d, ev = prep(tmp_path, monkeypatch, registered=False)
    with pytest.raises(SystemExit, match=REG.KEY):
        RUN.gate()


def test_gate_refuses_when_registry_ids_missing_or_check_red(tmp_path, monkeypatch):
    t, c, s, d, ev = prep(tmp_path, monkeypatch)
    ok = t.read_text(encoding="utf-8")
    t.write_text("\n".join(ln for ln in ok.splitlines() if not ln.startswith("S-IVF")) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="iv_reg --check"):
        RUN.gate()
    t.write_text(ok, encoding="utf-8")
    k = json.loads(c.read_text(encoding="utf-8"))
    k[REG.KEY]["n"] += 1
    T.dump(c, k)
    with pytest.raises(SystemExit, match="iv_reg --check"):
        RUN.gate()


def test_gate_refuses_when_registry_after_forecast(tmp_path, monkeypatch):     # parquet старше регистрации
    t, c, s, d, ev = prep(tmp_path, monkeypatch)
    import datetime as dt
    import os
    d.mkdir()
    p = d / "iv.parquet"
    p.write_bytes(b"x")
    ts = dt.datetime(2026, 11, 13, 3, 0, 0).timestamp()
    os.utime(p, (ts, ts))
    monkeypatch.setattr(REG, "check", lambda: REG.__dict__["_orig_check"](t, d, c))
    with pytest.raises(SystemExit, match="iv_reg --check"):
        RUN.gate()


def test_run_refuses_before_reading_rv_when_gate_red(tmp_path, monkeypatch):
    t, c, s, d, ev = prep(tmp_path, monkeypatch, registered=False)
    monkeypatch.setattr(RUN.DT, "phi_iv", lambda: (_ for _ in ()).throw(AssertionError("чтение до gate")))
    monkeypatch.setattr(RUN.DT, "y_f0", lambda: (_ for _ in ()).throw(AssertionError("RV прочитана до gate")))
    with pytest.raises(SystemExit):
        RUN.run("iv")


def test_run_refuses_overwrite_of_existing_output_and_writes_nothing_else(tmp_path, monkeypatch):
    n = 8
    monkeypatch.setattr(RUN, "gate", lambda: None)
    monkeypatch.setattr(RUN.DT, "phi_iv", lambda: (pd.date_range("2018-01-01", periods=n), np.zeros((n, 4))))
    monkeypatch.setattr(RUN.DT, "y_f0", lambda: (np.ones(n), np.ones(n)))
    monkeypatch.setattr(RUN.pd, "read_parquet", lambda *a, **k: pd.DataFrame(dict(t_plus=pd.date_range("2018-01-02", periods=n))))
    monkeypatch.setattr(RUN, "OUT", tmp_path)
    (tmp_path / "iv.parquet").write_bytes(b"x")
    with pytest.raises(SystemExit, match="перезапись отказана"):
        RUN.run("iv")
    assert (tmp_path / "iv.parquet").read_bytes() == b"x" and sorted(p.name for p in tmp_path.iterdir()) == ["iv.parquet"]


def synth(n=760, seed=3):
    r = np.random.default_rng(seed)
    d = pd.bdate_range("2018-01-01", periods=n + 1)
    return d[:n], d[1:].to_numpy("datetime64[ns]"), r.normal(size=(n, 4)), np.exp(r.normal(-0.08, 0.4, n)), np.exp(r.normal(0, 0.2, n))


def embed_problems(run_one, df_by_kind) -> list:
    bad = []
    for kind, df in df_by_kind.items():
        off = ~df["active"].to_numpy()
        if not off.any() or off.all():
            bad.append("%s: выборка без включения" % kind)
        elif df["F"].to_numpy()[off].tobytes() != df["F0"].to_numpy()[off].tobytes():
            bad.append("%s: до включения F ≠ F0 побитно" % kind)
    iv, ivc = df_by_kind["IV"], df_by_kind["IVC"]
    m = (iv["active"] & (iv["lam"] == 0.0)).to_numpy()
    if not m.any():
        bad.append("нет месяцев с λ* = 0 — вложение не проверено")
    elif iv["F"].to_numpy()[m].tobytes() != ivc["F"].to_numpy()[m].tobytes():
        bad.append("λ* = 0: IV ≠ IVC побитно")
    return bad


@pytest.fixture(scope="module")
def runs():
    d, tp, Phi, y, F0 = synth()
    return d, tp, Phi, y, F0, {k: RUN.run_one(k, d, Phi, y, F0, tp) for k in ("IV", "IVC")}


def test_run_one_columns_f_is_f0_exp_lnr_and_rv_is_y_f0(runs):
    d, tp, Phi, y, F0, out = runs
    df = out["IV"]
    assert np.array_equal(df["rv"].to_numpy(), y * F0) and np.array_equal(df["F0"].to_numpy(), F0) and np.array_equal(df["F"].to_numpy(), F0 * np.exp(df["lnr"].to_numpy()))
    assert len(df) == len(d) and df["active"].any() and (df["d"].to_numpy() == d.to_numpy()).all()


def test_embedding_before_inclusion_and_lambda_zero_is_ivc_bitwise(runs):
    assert embed_problems(None, runs[5]) == []


def test_mut_f_shifted_before_inclusion_is_caught(runs):
    bad = {k: v.copy() for k, v in runs[5].items()}
    bad["IV"].loc[~bad["IV"]["active"], "F"] *= 1.0 + 1e-12
    assert any("до включения" in b for b in embed_problems(None, bad))


def test_mut_lambda_zero_not_ivc_is_caught(runs):
    bad = {k: v.copy() for k, v in runs[5].items()}
    m = bad["IV"]["active"] & (bad["IV"]["lam"] == 0.0)
    bad["IV"].loc[m, "F"] *= 1.0 + 1e-12
    assert any("IV ≠ IVC" in b for b in embed_problems(None, bad))


def test_mut_f_without_exp_is_caught(runs):     # F = F0·lnr вместо F0·exp(lnr)
    d, tp, Phi, y, F0, out = runs
    bad = out["IV"].copy()
    bad["F"] = F0 * bad["lnr"].to_numpy()
    assert not np.array_equal(bad["F"].to_numpy(), F0 * np.exp(out["IV"]["lnr"].to_numpy()))
    assert embed_problems(None, {"IV": bad, "IVC": out["IVC"]}) != []
