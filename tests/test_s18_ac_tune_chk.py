"""AC-TUNE-T, тестировщик: боевой путь счёта повтора (`ac_tune.one` → `AC.ctx` → `al_rule.walk2`, № 182 в; Н.1 `al_tune.n1_check` без правок) и проверки `ac_tune_chk` только читают (AC-M12; N.G1).
`one` — на заглушках `AO.world`, `AC.ctx`, `AR.walk2`, `AT.n1_check`, `AC.e_of` (счёт не запускается): проверяется проводка — оба уровня, оба ряда, обе процедуры, мера против F* мира, Н.1 на каждом проходе, учёт чтения проверочного набора.
`run`/`check_all` — на копиях в tmp (WATCH, AC_DIR, CKPT, CSV); мутант `run` без сравнения sha ловится. Медленный путь (`AC_SLOW=1`): настоящий пересчёт r = 0 боевым `walk2`, до/после sha всех выходов и `AC/`.
Боевых записей нет; проверочный набор не вызывается."""
import os
import shutil

import numpy as np
import pandas as pd
import pytest

import s18_ac_syn_helpers as H


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


def walk_tables(seed=0):
    rng = np.random.default_rng(seed)
    n = 8
    df = pd.DataFrame(dict(refit_R=np.repeat(np.arange(4), 2), active=True, tie=np.tile([True, False], 4), lam=np.tile([0.1, 0.0], 4), gam_c=0.3, gam_p=0.2,
                           F=rng.uniform(1, 2, n), F_fr=rng.uniform(1, 2, n)))
    return df, df.assign(F=df["F"] * 1.1, F_fr=df["F_fr"] * 1.2)


def test_one_wiring_levels_kinds_procs_measure_against_world_F_and_N1_each_pass(monkeypatch):
    T = H.tune()
    seen, n1 = [], []
    g = dict(F=np.arange(1.0, 9.0))

    def ctx(kind, level, gen):
        seen.append((kind, level, gen is g))
        return (kind, level)

    def walk2(c):
        o, n = walk_tables({"AM": 0, "AMT": 1}[c[0]] + {"A": 0, "B": 5}[c[1]])
        return dict(old=o, new=n)

    def n1c(o, n):
        n1.append(1)
        return (["Н.1 тест"] if len(n1) == 3 else []), 4, 2, 1
    monkeypatch.setattr(T.AO, "world", lambda scen, r: g)
    monkeypatch.setattr(T.AC, "ctx", ctx)
    monkeypatch.setattr(T.AR, "walk2", walk2)
    monkeypatch.setattr(T.AT, "n1_check", n1c)
    monkeypatch.setattr(T.AC, "e_of", lambda fs, f: float(np.mean(f) / np.mean(fs)))
    monkeypatch.setattr(T.AC, "CALLS", [("tune", 0, "cal")])
    o = T.one(("mem", 3))
    assert sorted(seen) == [("AM", "A", True), ("AM", "B", True), ("AMT", "A", True), ("AMT", "B", True)] and len(n1) == 4
    assert len(o["bad"]) == 1 and "Н.1" in o["bad"][0] and "r=3" in o["bad"][0] and (o["bad_calls"], o["leaked"]) == (0, 0)
    f = o["f"]
    assert (f["n1m"], f["n1t"], f["n1c"]) == (16.0, 8.0, 4.0)
    assert all(("e.%s.%s.%s" % (lv, k, p)) in f and ("efr.%s.%s.%s" % (lv, k, p)) in f for lv in "AB" for k in ("AM", "AMT") for p in ("old", "new"))
    o_t, n_t = walk_tables(1 + 5)                                  # ряд AMT, уровень Б
    assert f["e.B.AMT.old"] == pytest.approx(o_t["F"].mean() / 4.5) and f["e.B.AMT.new"] == pytest.approx(n_t["F"].mean() / 4.5)      # против F* мира (mean 4,5)
    assert f["efr.B.AMT.new"] == pytest.approx(n_t["F_fr"].mean() / 4.5) and f["e.B.AMT.new"] != f["e.A.AMT.new"]
    assert f["tf.B.AM"] == 1.0 and f["gam_c.A.AMT"] == pytest.approx(0.3) and f["lam_0.1.B.AM"] == 1.0 and f["lam_0.B.AM"] == 0.0 and f["chg.B.AM"] == 0.25
    monkeypatch.setattr(T.AC, "CALLS", [("tune", 0, "cal"), ("valid", 0, "cal")])           # чтение проверочного набора учитывается
    assert T.one(("int", 0))["bad_calls"] == 1


def test_one_new_over_old_uses_the_same_world_not_different_noise(monkeypatch):
    T = H.tune()
    worlds = []
    monkeypatch.setattr(T.AO, "world", lambda scen, r: worlds.append((scen, r)) or dict(F=np.ones(8)))
    monkeypatch.setattr(T.AC, "ctx", lambda k, lv, g: (k, lv))
    monkeypatch.setattr(T.AR, "walk2", lambda c: dict(zip(("old", "new"), walk_tables())))
    monkeypatch.setattr(T.AT, "n1_check", lambda o, n: ([], 4, 2, 1))
    monkeypatch.setattr(T.AC, "e_of", lambda fs, f: 0.0)
    T.one(("null", 5))
    assert worlds == [("null", 5)]                                  # один мир на повтор: AC-M21


@pytest.fixture()
def tmpenv(tmp_path, monkeypatch):
    chk = H.tune_chk()
    csv, ck, ac = tmp_path / "S_AC_TUNE.csv", H.copy_ckpt(tmp_path), tmp_path / "AC"
    shutil.copy(H.CSV_TUNE, csv)
    ac.mkdir()
    (ac / "x.npz").write_bytes(b"1")
    tr = tmp_path / "ALL_TRIALS.csv"
    tr.write_bytes(H.TRIALS.read_bytes())
    monkeypatch.setattr(chk, "CKPT", ck)
    monkeypatch.setattr(chk, "WATCH", [csv, ck, tr])
    monkeypatch.setattr(chk, "AC_DIR", ac)
    monkeypatch.setattr(chk.T, "CSV", csv)
    return dict(chk=chk, csv=csv, ck=ck, ac=ac, tr=tr, mp=monkeypatch, path=tmp_path)


@pytest.mark.parametrize("target", ["csv", "ck", "tr", "ac_new", "ac_changed", "ac_removed"])
def test_run_fails_when_check_writes_any_output(tmpenv, target, capsys):
    e = tmpenv

    def writer():
        if target == "ac_new":
            (e["ac"] / "new.npz").write_bytes(b"2")
        elif target == "ac_changed":
            (e["ac"] / "x.npz").write_bytes(b"3")
        elif target == "ac_removed":
            (e["ac"] / "x.npz").unlink()
        else:
            p = e[target]
            p.write_bytes(p.read_bytes() + b" ")
        return []
    assert e["chk"].run(writer, "--x") == 1 and "FAIL" in capsys.readouterr().out


def test_run_ok_for_reader_and_mutant_without_comparison_is_caught(tmpenv, capsys):
    e = tmpenv
    assert e["chk"].run(lambda: [], "--x") == 0
    m = H.mutant("ac_tune_chk", [("ok = _hashes() == before", "ok = True", 1)], e["path"])
    for k, v in (("CKPT", e["ck"]), ("WATCH", [e["csv"], e["ck"], e["tr"]]), ("AC_DIR", e["ac"])):
        setattr(m, k, v)
    assert m.run(lambda: (e["csv"].write_bytes(b"x"), [])[1], "--x") == 0      # мутант пропускает запись — честный `run` её ловит (тест выше)
    e["csv"].write_bytes(H.CSV_TUNE.read_bytes())
    assert e["chk"].run(lambda: (e["csv"].write_bytes(b"x"), [])[1], "--x") == 1


def stub_one(e, monkeypatch, tweak=None, bad_calls=0):
    T = e["chk"].T
    df = pd.read_csv(e["csv"], dtype=str)
    F = T.flat_of([(k, float(v), s) for k, v, s in df.itertuples(index=False)])

    def one(a):
        f = dict(F[(a[0], a[1])])
        if tweak:
            tweak(f)
        return dict(scen=a[0], r=a[1], f=f, bad=[], bad_calls=bad_calls, leaked=0, wall=0.0)
    monkeypatch.setattr(T, "one", one)


def test_check_all_honest_on_real_outputs_and_does_not_write(tmpenv, monkeypatch):
    e = tmpenv
    stub_one(e, monkeypatch)
    before = (H.sha(e["csv"]), H.sha(e["ck"]))
    assert e["chk"].run(e["chk"].check_all, "--check") == 0
    assert (H.sha(e["csv"]), H.sha(e["ck"])) == before


def test_check_all_fails_on_recompute_mismatch_tampered_csv_and_validation_read(tmpenv, monkeypatch):
    e = tmpenv
    stub_one(e, monkeypatch, tweak=lambda f: f.__setitem__("e.B.AM.new", f["e.B.AM.new"] + 1e-9))
    assert e["chk"].check_all()                                               # пересчёт расходится с CSV на 1e-9 — ошибка
    stub_one(e, monkeypatch, bad_calls=1)
    assert any("проверочный набор" in b for b in e["chk"].check_all())
    stub_one(e, monkeypatch)
    e["csv"].write_text(e["csv"].read_text(encoding="utf-8").replace("N3.R,96.0", "N3.R,64.0"), encoding="utf-8")
    assert e["chk"].check_all()                                               # sha CSV ≠ ключу, R ≠ pick_R


@pytest.mark.skipif(os.environ.get("AC_SLOW") != "1", reason="AC_SLOW=1: настоящий пересчёт r = 0 боевым walk2 (минуты)")
def test_slow_real_check_all_reads_only():
    chk = H.tune_chk()
    h0 = {str(p): H.sha(p) for p in [H.CSV_TUNE, H.CKPT, H.TRIALS] + sorted(H.AC_DIR.rglob("*")) if p.is_file()}
    assert chk.run(chk.check_all, "--check") == 0
    assert {str(p): H.sha(p) for p in [H.CSV_TUNE, H.CKPT, H.TRIALS] + sorted(H.AC_DIR.rglob("*")) if p.is_file()} == h0
