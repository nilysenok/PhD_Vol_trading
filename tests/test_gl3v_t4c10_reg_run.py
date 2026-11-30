"""Р7-K10, K10-3/K10-4: регистрация 27 пар до счёта, сторож, запись ряда (`run10`), `--check` только читает, N по своим строкам, правило принятия, к2. Реестр и каталог рядов — в tmp_path;
боевой реестр не пишется (заглушка `no_real_registry_writes`). Кадры синтетические (17 бумаг × сессии 2017–2021); N перестановок к2 сокращено monkeypatch'ем (в бою 99/19)."""
from __future__ import annotations

import hashlib
import pickle

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c10 import calc10 as CA, feat10 as FE, io10 as IO, ladder10 as LD, perm10 as PM, reg10 as RG, run10 as RUN
from tests.gl3v_t4c9_helpers import no_real_registry_writes  # noqa: F401

pytestmark = pytest.mark.usefixtures("no_real_registry_writes")


@pytest.fixture(autouse=True)
def small_n(monkeypatch):
    monkeypatch.setattr(PM, "N_PERM", {1: {"INT": 3, "HG": 2, "F1": 2}, 22: {"HD22": 3}})


def frame(h, nt=17, seed=3, info=1.0):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2017-01-02", "2021-12-30")
    n = len(cal)
    parts = []
    for t in range(nt):
        lat = np.zeros(n)
        for i in range(1, n):
            lat[i] = 0.96 * lat[i - 1] + rng.normal(0, 0.1)
        lat = lat - 8.0 + 0.1 * t
        idx = np.arange(n - h)
        sig = rng.normal(size=len(idx))
        ly = lat[idx + h] + rng.normal(0, 0.25, len(idx)) + (0.4 * info * sig if h == 1 else 0.0)
        X = rng.normal(size=(len(idx), len(FE.INT_COLS)))
        X[:, FE.INT_COLS.index("r1")] = sig
        df = pd.DataFrame({"date": cal[idx], "ticker": f"T{t:02d}", "tp": cal[idx + h], "y": np.exp(ly), "b0": lat[idx] + rng.normal(0, 0.1, len(idx)), "lk": lat[idx] + rng.normal(0, 0.1, len(idx))})
        if info == 0.0:
            df["lk"] = df["b0"]                                                  # без сигнала: опоры совпадают, усреднение двух опор выигрыша не даёт
        df["dir"] = lat[idx + h] + rng.normal(0, 0.05, len(idx)) if h == 22 else np.nan
        parts.append((df, X))
    df = pd.concat([p[0] for p in parts], ignore_index=True)
    X = np.vstack([p[1] for p in parts])
    o = np.lexsort((df["ticker"].to_numpy(), df["date"].to_numpy()))
    df, X = df.iloc[o].reset_index(drop=True), X[o]
    ns = lambda s: s.to_numpy("datetime64[ns]")  # noqa: E731
    fr = dict(h=h, key=df[["date", "ticker", "y", "tp"]].copy(), tk=pd.factorize(df["ticker"], sort=True)[0], d=ns(df["date"]), tp=ns(df["tp"]), y=df["y"].to_numpy(float), b0=df["b0"].to_numpy(float),
              lk=df["lk"].to_numpy(float), n_in=len(df), c1k=np.full(len(df), -8.0))
    if h == 1:
        fr |= dict(X=X, cols=list(FE.INT_COLS))
    else:
        fr |= dict(m22=df["b0"].to_numpy(float) + 0.05, dir=df["dir"].to_numpy(float))
    return fr


def fresh(tmp_path):
    return tmp_path / "REESTR.csv", tmp_path / "out"


def test_dry_run_writes_nothing_and_write_registers_27_before_any_result(tmp_path):
    path, _ = fresh(tmp_path)
    assert len(RG.register(path, dry=True)) == 27 and not path.exists()
    RG.register(path, dry=False)
    rows = reestr.read(path)
    assert len(rows) == 27 and {r["kind"] for r in rows} == {"reg"} and {r["scope"] for r in rows} == {"dev"}
    assert RG.n_own(path) == 27 and len({r["code_sha"] for r in rows}) == 1 and len({r["params_sha"] for r in rows}) == 1
    assert {r["id"] for r in rows if r["h"] == "5"} == {"T4C10H5.G"} and sum(1 for r in rows if r["h"] == "1") == 17 and sum(1 for r in rows if r["h"] == "22") == 9
    g = next(r for r in rows if r["id"] == "T4C10H1.G")["note"]
    assert "посчитано до регистрации (Р7-ARH10)" in g and "e1_resid.py" in g
    with pytest.raises(reestr.RegistryError):
        RG.register(path, dry=False)


def test_refusals_before_any_write(tmp_path):
    path, _ = fresh(tmp_path)
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False, pairs=[("T4C10H1.NOPE", 1)])
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False, pairs=[("T4C10H1.B0", 1), ("T4C10H1.B0", 1)])
    assert not path.exists()
    RG.register(path, dry=False)
    reestr.record("T4C10H1.B0", 0.5, path, h=1)
    with pytest.raises(RG.Refusal):                                            # регистрация после счёта (№ 174)
        RG.register(path, dry=False)
    for bad in (["--bad"], [], ["--write", "--dry-run"], ["x"]):
        with pytest.raises(SystemExit):
            RG.main(bad)


def test_n_own_counts_only_own_rows_not_registry_tail(tmp_path):
    path, _ = fresh(tmp_path)
    RG.register(path, dry=False)
    reestr.register("T9X.B", "T9", "C2", "dev", "c", "p", "", path, h=5)
    assert RG.n_own(path) == 27 and len(reestr.read(path)) == 28


def test_pin_mutation_refuses_registration(tmp_path, monkeypatch):
    path, _ = fresh(tmp_path)
    monkeypatch.setitem(RG.K.PIN, "KAL/KAL.HARJ.KL1.dev.h1.parquet", "0" * 64)
    with pytest.raises(RG.Refusal):
        RG.register(path, dry=False)
    assert not path.exists()


def test_code_sha_follows_closure_and_excludes_io_layers():
    names = {p.name for p in RG.closure() if "t4c10" in str(p)}
    assert {"kadr10.py", "feat10.py", "form10.py", "walk10.py", "dir22.py", "hd22.py", "ser10.py", "stat10.py", "perm10.py", "calc10.py", "ladder10.py"} <= names
    assert not names & {"reg10.py", "run10.py", "io10.py", "rep10.py", "full10.py", "repf10.py"}


def test_guard_refuses_unregistered_changed_sha_h5_and_done(tmp_path):
    path, out = fresh(tmp_path)
    out.mkdir()
    with pytest.raises(RUN.NotRegistered):
        RUN.guard(22, path, out=out, pin=False)
    RG.register(path, dry=False)
    RUN.guard(22, path, out=out, pin=False)
    with pytest.raises(RUN.NotRegistered):
        RUN.guard(22, path, sha=("x" * 64, "y" * 64), out=out, pin=False)
    for h in (5, 7):
        with pytest.raises(RUN.NotRegistered):
            RUN.guard(h, path, out=out, pin=False)
    for bad in (["--h", "5"], ["--h", "9"], ["--zzz"], []):
        with pytest.raises(SystemExit):
            RUN.parse(bad)


def run_synth(h, tmp_path, **kw):
    path, out = fresh(tmp_path)
    out.mkdir(exist_ok=True)
    if not path.exists():
        RG.register(path, dry=False)
    fr = frame(h, **kw)
    return RUN.run_h(h, path, out, fr=fr, pin=False, log=lambda *_: None), path, out, fr


def test_h22_end_to_end_synthetic_registers_results_and_check_is_green(tmp_path):
    u, path, out, fr = run_synth(22, tmp_path)
    assert u["f_name"] == "HD22" and u["c2"]["n"] == 3 and IO.unit_path(22, out).exists()
    assert IO.check_file(22, out, path) == []
    res = {r["id"]: float(r["qlike_dev"]) for r in reestr.read(path) if r["kind"] == "res"}
    assert set(res) == {LD.pid(22, i) for i in ("B0", "DIR22", "HD22", "HD22L", "HD22p", "F", "C1k", "C2k")}        # G — диагностика, числа нет; K — не зарегистрирована
    assert res[LD.pid(22, "F")] == pytest.approx(res[LD.pid(22, "HD22")])
    with pytest.raises(RUN.NotRegistered):
        RUN.run_h(22, path, out, fr=fr, pin=False, log=lambda *_: None)          # повторный счёт отказан
    assert {"HD22|HD22L", "HD22|M22", "DIR22|K", "HD22|DIR22"} == set(u["mech"])


def test_h1_end_to_end_synthetic_order_and_check(tmp_path):
    u, path, out, fr = run_synth(1, tmp_path)
    assert u["f_name"] in ("F1", "HG", "INT") and u["accepted"] and u["c2"]["n"] == PM.n_perm(1, u["f_name"])
    order = [s for s in LD.ORDER[1] if u["rows"][s]["pass"]]
    assert u["f_name"] == order[0]                                              # принята первая из F1 → HG → INT, прошедшая R1
    assert IO.check_file(1, out, path) == []
    assert {"INT|K", "INT|INTl", "INT|INTn", "INT|INTg", "INT+|INT"} == set(u["mech"])
    assert u["series"]["F"].tolist() == u["series"][u["f_name"]].tolist()


def test_h1_no_signal_keeps_base_and_no_c2(tmp_path):
    u, path, out, fr = run_synth(1, tmp_path, info=0.0)
    assert u["f_name"] == "B0" and u["c2"] is None and not u["accepted"]
    assert np.array_equal(u["series"]["F"], u["series"]["B0"]) and "T4C10H1.C2k" not in {r["id"] for r in reestr.read(path) if r["kind"] == "res"}
    assert IO.check_file(1, out, path) == []


def test_check_is_read_only_and_catches_tampering(tmp_path):
    u, path, out, fr = run_synth(22, tmp_path)
    p = IO.unit_path(22, out)
    snap = lambda: (hashlib.sha256(p.read_bytes()).hexdigest(), hashlib.sha256(path.read_bytes()).hexdigest(), sorted(x.name for x in out.iterdir()), sorted(x.name for x in path.parent.iterdir()))  # noqa: E731
    h0 = snap()
    assert RUN.check((22,), path, out, log=lambda *_: None) == 0 and h0 == snap()
    obj = pickle.loads(p.read_bytes())
    obj["u"]["series"]["HD22"] = obj["u"]["series"]["HD22"] + 1e-6              # подмена ряда при нетронутом digest
    p.write_bytes(pickle.dumps(obj))
    assert "digest" in " ".join(IO.check_file(22, out, path))
    obj["digest"] = IO.digest(obj["u"])                                         # подмена вместе с digest — ловит пересчёт из входа
    p.write_bytes(pickle.dumps(obj))
    assert any("HD22" in s for s in IO.check_file(22, out, path))


def test_check_catches_registry_value_changed(tmp_path):
    u, path, out, fr = run_synth(22, tmp_path)
    txt = path.read_text(encoding="utf-8").splitlines()
    i = next(k for k, s in enumerate(txt) if s.startswith("res,T4C10H22.B0,"))
    parts = txt[i].split(",")
    parts[-2] = repr(float(parts[-2]) + 1e-3)
    txt[i] = ",".join(parts)
    path.write_text("\n".join(txt) + "\n", encoding="utf-8")
    assert any("T4C10H22.B0" in s for s in IO.check_file(22, out, path))


def test_c2k_p_formula_and_record_values():
    fr = frame(22)
    u = CA.compute(fr, with_c2=True, log=lambda *_: None)
    c2 = u["c2"]
    assert c2["p"] == pytest.approx((1 + c2["n_le"]) / (c2["n"] + 1)) and c2["n_le"] == sum(x <= u["f_score"]["m17"] for x in c2["m17_perm"]) and c2["seeds"] == [1, 2, 3]
    v = CA.record_values(u)
    assert v["F"] == v["HD22"] and v["C2k"] == pytest.approx(float(np.mean(c2["d1_perm"]))) and "G" not in v
