"""S-T-REG (Ж-262), тестировщик: мутации реестра и порядка записи (mutations.md № 30, 103, 123, 164 / 166; спецификация T-M11, T-M12) и порядок `t_run`: отказ без регистрации и без истинного C0.
Подложенные реализации — копии порядка действий; детектор обязан быть непустым. Всё через tmp: боевые реестр, CHECKPOINT и T/ не пишутся."""
import hashlib
import datetime as dt
import json
import os
import types

import pandas as pd
import pytest

import test_s18_t_reg as T
from models_v2.s18 import t_reg as G

ORIG_REGISTER, ORIG_CHECK = G.register, G.check


def refused_before_write(fn, tmp_path) -> list:
    """Нет ключа S.T.C0: отказ обязан быть ДО любой записи в реестр."""
    t, c, s, d = T.setup(tmp_path, c0=None)
    try:
        fn(now=T.NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    except SystemExit:
        pass
    return ["реестр изменён до отказа"] * (t.read_text(encoding="utf-8") != T.HEAD)


def late_registry_problems(fn, tmp_path) -> list:
    """Реестр позже прогноза (T-M12): есть T/rckt.parquet — регистрация обязана быть отказана, реестр не тронут (№ 30)."""
    t, c, s, d = T.setup(tmp_path)
    d.mkdir()
    (d / "rckt.parquet").write_bytes(b"x")
    try:
        fn(now=T.NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    except SystemExit:
        return ["реестр изменён"] * (t.read_text(encoding="utf-8") != T.HEAD)
    return ["регистрация допущена при готовом parquet"]


def n_problems(tmp_path) -> list:
    t, c, s, d = T.setup(tmp_path)
    G.register(now=T.NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    k = T.key(c)
    return ["N = %s, N_wide = %s вместо 863 / 3431" % (k["n"], k["n_wide"])] * (k["n"] != 863 or k["n_wide"] != 3431)


def c0_false_problems(tmp_path) -> list:
    t, c, s, d = T.setup(tmp_path, c0=False)
    G.register(now=T.NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    k = T.key(c)
    return ["при C0 ложном N вырос: %s" % k["n"]] * (k["n"] != 858 or k["n_wide"] != 3421)


def position_problems(check_fn, tmp_path) -> list:
    t, c, s, d = T.reg(tmp_path)
    with t.open("a", encoding="utf-8") as fh:
        fh.write("Z9,другой лист,ф,п,зарегистрирована,12.11.2026 23:00:00\n")
    return ["чужая строка после наших пяти сломала проверку: %s" % b for b in check_fn(t, d, c)]


def mtime_problems(check_fn, tmp_path) -> list:
    t, c, s, d = T.reg(tmp_path)
    d.mkdir()
    p = d / "rcdt.parquet"
    p.write_bytes(b"x")
    ts = dt.datetime(2026, 11, 12, 22, 0, 0).timestamp()
    os.utime(p, (ts, ts))     # ряд старше регистрации (22:30:00)
    return ["registered_at позже parquet не замечено"] * (check_fn(t, d, c) == [])


def readonly_problems(check_fn, tmp_path) -> list:
    t, c, s, d = T.reg(tmp_path)
    d.mkdir()
    (d / "rckt.parquet").write_bytes(b"x")
    snap = lambda: {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(tmp_path.rglob("*")) if p.is_file()}
    before = snap()
    check_fn(t, d, c)
    return ["check изменил файлы: %s" % sorted(set(snap().items()) ^ set(before.items()))] * (snap() != before)


def merge_problems(register_fn, tmp_path) -> list:
    t, c, s, d = T.setup(tmp_path)
    before = json.loads(c.read_text(encoding="utf-8"))
    register_fn(now=T.NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    after = json.loads(c.read_text(encoding="utf-8"))
    return ["чужие ключи изменены: %s" % sorted(k for k in before if after.get(k) != before[k])] * any(after.get(k) != before[k] for k in before)


def prior_problems(check_fn, tmp_path) -> list:
    t, c, s, d = T.reg(tmp_path)
    t.write_text(t.read_text(encoding="utf-8").replace("формула,пар", "формула,ПАР", 1), encoding="utf-8")
    return ["правка прежней части реестра не замечена"] * (check_fn(t, d, c) == [])


def test_honest_detectors_are_clean(tmp_path):
    fns = (lambda p: refused_before_write(G.register, p), lambda p: late_registry_problems(G.register, p), n_problems, c0_false_problems, lambda p: position_problems(G.check, p),
           lambda p: mtime_problems(G.check, p), lambda p: readonly_problems(G.check, p), lambda p: merge_problems(G.register, p), lambda p: prior_problems(G.check, p))
    for i, f in enumerate(fns):
        (tmp_path / str(i)).mkdir()
        assert f(tmp_path / str(i)) == [], i


def test_mut_registry_written_before_c0_check_is_caught(tmp_path):
    def register(now=None, trials=G.TRIALS, t_dir=G.T_DIR, ckpt=G.CKPT, spec=G.SPEC):
        with trials.open("a", encoding="utf-8", newline="") as fh:
            fh.write(pd.DataFrame([dict(zip(G.COLS, (*r, now))) for r in G.ROWS(True)])[G.COLS].to_csv(index=False, header=False, lineterminator="\n"))
        return ORIG_REGISTER(now=now, trials=trials, t_dir=t_dir, ckpt=ckpt, spec=spec)
    assert refused_before_write(register, tmp_path) != []


def test_mut_t_m12_registry_after_forecast_is_not_refused_is_caught(tmp_path):     # T-M12 / № 30
    assert late_registry_problems(lambda **kw: ORIG_REGISTER(**{**kw, "t_dir": tmp_path / "пусто"}), tmp_path) != []


def test_mut_t_m12_registry_written_even_if_parquet_exists_is_caught(tmp_path):
    def register(**kw):
        with kw["trials"].open("a", encoding="utf-8") as fh:
            fh.write("S-RCKT,x,y,z,w,%s\n" % kw["now"])
        return ORIG_REGISTER(**kw)
    assert late_registry_problems(register, tmp_path) != []


def test_mut_t_m12_only_one_of_five_parquet_names_watched_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "OUT", ("rcktp", "rckts", "rckt0", "rcdt"))     # rckt.parquet не сторожится
    assert late_registry_problems(G.register, tmp_path) != []


def test_mut_wrong_add_to_n_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ADD", 1)
    assert n_problems(tmp_path) != []


def test_mut_wrong_add_wide_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ADD_WIDE", 5)
    assert n_problems(tmp_path) != []


def test_mut_n_grows_when_c0_false_is_caught(tmp_path):
    def register(**kw):     # мутант: ADD прибавляется и при C0 ложном
        n = ORIG_REGISTER(**kw)
        k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
        k[G.KEY]["n"] += G.ADD
        k[G.KEY]["n_wide"] += G.ADD_WIDE
        T.dump(kw["ckpt"], k)
        return n
    t, c, s, d = T.setup(tmp_path, c0=False)
    register(now=T.NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    assert any(G.KEY in b for b in G.check(t, d, c))     # проверка замечает рост N при C0 ложном
    k = T.key(c)
    assert (k["n"], k["n_wide"]) != (858, 3421)           # и детектор c0_false_problems по этим числам непуст


def test_mut_check_by_position_of_last_five_rows_is_caught(tmp_path):     # № 164 / 166
    def check(trials=G.TRIALS, t_dir=G.T_DIR, ckpt=G.CKPT):
        cur = G._read(trials)
        return [] if list(cur["id"].tail(5)) == list(G.IDS) else ["строки реестра: хвост ≠ нашим пяти"]
    assert position_problems(check, tmp_path) != []


def test_mut_check_ignores_parquet_mtime_is_caught(tmp_path):     # № 30
    assert mtime_problems(lambda t, d, c: ORIG_CHECK(t, d / "нет", c), tmp_path) != []


def test_mut_t_m11_check_that_writes_is_caught(tmp_path):     # T-M11 / № 123
    def check(t, d, c):
        (tmp_path / "check.log").write_text("ok", encoding="utf-8")
        return ORIG_CHECK(t, d, c)
    assert readonly_problems(check, tmp_path) != []


def test_mut_t_m11_check_rewrites_trials_or_checkpoint_is_caught(tmp_path):
    def check_t(t, d, c):
        t.write_text(t.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        return ORIG_CHECK(t, d, c)
    def check_c(t, d, c):
        c.write_text(c.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        return ORIG_CHECK(t, d, c)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert readonly_problems(check_t, tmp_path / "a") != [] and readonly_problems(check_c, tmp_path / "b") != []


def test_mut_t_m11_check_touches_mtime_of_parquet_is_caught(tmp_path):
    def check(t, d, c):
        (d / "rckt.parquet").write_bytes(b"y")
        return ORIG_CHECK(t, d, c)
    assert readonly_problems(check, tmp_path) != []


def test_mut_merge_replaces_whole_checkpoint_is_caught(tmp_path):     # № 145
    def register(**kw):
        ORIG_REGISTER(**kw)
        k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
        kw["ckpt"].write_text(json.dumps({G.KEY: k[G.KEY]}, indent=1, sort_keys=True), encoding="utf-8")
    assert merge_problems(register, tmp_path) != []


def test_mut_prior_hash_not_checked_is_caught(tmp_path):
    def check(t, d, c):
        k = json.loads(c.read_text(encoding="utf-8"))
        k[G.KEY].pop("prior_bytes", None)
        (tmp_path / "k.json").write_text(json.dumps(k), encoding="utf-8")
        return ORIG_CHECK(t, d, tmp_path / "k.json")
    assert prior_problems(check, tmp_path) != []


# ───────── t_run: порядок и отказы ─────────
@pytest.fixture
def run_env(tmp_path, monkeypatch):
    from models_v2.s18 import t_run as R
    t, c, s, d = T.reg(tmp_path)
    monkeypatch.setattr(R.TR, "CKPT", c)
    monkeypatch.setattr(R.TR, "check", lambda *a, **k: ORIG_CHECK(t, d, c))
    calls = []
    monkeypatch.setattr(R.TW, "run", lambda v, *a, **k: calls.append(v) or [1, 2])
    return R, c, calls


def test_t_run_refuses_without_registration_key_before_any_walk(run_env):
    R, c, calls = run_env
    k = json.loads(c.read_text(encoding="utf-8"))
    k.pop(G.KEY)
    T.dump(c, k)
    with pytest.raises(SystemExit, match="реестр до прогноза"):
        R.run_all(("rckt",))
    assert calls == []


def test_t_run_refuses_when_c0_false_even_if_registered(tmp_path, monkeypatch):
    from models_v2.s18 import t_run as R
    t, c, s, d = T.reg(tmp_path, c0=False)
    monkeypatch.setattr(R.TR, "CKPT", c)
    calls = []
    monkeypatch.setattr(R.TW, "run", lambda v, *a, **k: calls.append(v) or [1])
    with pytest.raises(SystemExit, match="c0 не истинно"):
        R.run_all(("rckt",))
    assert calls == []


def test_t_run_refuses_without_c0_key(run_env):
    R, c, calls = run_env
    k = json.loads(c.read_text(encoding="utf-8"))
    k.pop(G.C0KEY)
    T.dump(c, k)
    with pytest.raises(SystemExit):
        R.run_all(("rckt",))
    assert calls == []


def test_t_run_refuses_when_reg_check_is_red(run_env, monkeypatch):
    R, c, calls = run_env
    monkeypatch.setattr(R.TR, "check", lambda *a, **k: ["registered_at не раньше mtime"])
    with pytest.raises(SystemExit, match="t_reg --check"):
        R.run_all(("rckt",))
    assert calls == []


def test_t_run_runs_after_gate_in_order_and_gate_is_first(run_env):
    R, c, calls = run_env
    out = R.run_all(R.TR.OUT)
    assert calls == list(G.OUT) and set(out) == set(G.OUT)


def test_t_run_stop_rule_over_300_s(run_env, monkeypatch):
    R, c, calls = run_env
    clock = iter([0.0, 301.0, 1000.0])
    monkeypatch.setattr(R, "time", types.SimpleNamespace(time=lambda: next(clock)))     # только в модуле t_run, не глобальные часы
    with pytest.raises(SystemExit, match="300"):
        R.run_all(("rckt", "rcktp"))
    assert calls == ["rckt"]


def test_mut_t_run_without_gate_is_caught(tmp_path, monkeypatch):     # прогон без регистрации обязан быть отказан
    from models_v2.s18 import t_run as R
    t, c, s, d = T.setup(tmp_path)     # регистрации нет
    monkeypatch.setattr(R.TR, "CKPT", c)
    calls = []
    monkeypatch.setattr(R.TW, "run", lambda v, *a, **k: calls.append(v) or [1])
    with pytest.raises(SystemExit):
        R.run_all(("rckt",))
    assert calls == []
    monkeypatch.setattr(R, "gate", lambda: None)     # мутант: ворота сняты — прогон допущен
    R.run_all(("rckt",))
    assert calls == ["rckt"]
