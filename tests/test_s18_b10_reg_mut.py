"""S-B10-IMPL-3 (Ж-260), тестировщик: мутации регистратора и порядка записи (mutations.md № 30, 103, 123, 145, 164 / 166, 174, 178).
Подложенные реализации — копии порядка действий; честный детектор обязан быть чистым, мутант — непустым. Всё через tmp."""
import datetime as dt
import hashlib
import json
import os

import pandas as pd

from models_v2.s18 import b10_reg as G
import test_s18_b10_reg as T

ORIG_REGISTER, ORIG_CHECK = G.register, G.check


def late_registry_problems(fn, tmp_path) -> list:
    """Реестр позже прогноза: есть B10/*.parquet — регистрация обязана быть отказана, реестр не тронут (№ 30, 174)."""
    t, c, s, d = T.setup(tmp_path)
    d.mkdir()
    (d / "b10.parquet").write_bytes(b"x")
    try:
        fn(T.NOW, t, d, c, s)
    except SystemExit:
        return ["реестр изменён"] * (t.read_text(encoding="utf-8") != T.HEAD)
    return ["регистрация допущена при готовом parquet"]


def refused_before_write(fn, tmp_path) -> list:
    t, c, s, d = T.setup(tmp_path)
    T.dump(c, {"x": 1})
    try:
        fn(T.NOW, t, d, c, s)
    except SystemExit:
        pass
    return ["реестр изменён до отказа"] * (t.read_text(encoding="utf-8") != T.HEAD)


def n_problems(tmp_path) -> list:
    t, c, s, d = T.setup(tmp_path)
    G.register(T.NOW, t, d, c, s)
    k = T.load(c)[G.KEY]
    return ["N = %s, N_wide = %s вместо 863 / 3431" % (k["n"], k["n_wide"])] * (k["n"] != 863 or k["n_wide"] != 3431)


def merge_problems(fn, tmp_path) -> list:
    """№ 145: прочие ключи CHECKPOINT после регистрации на месте и не изменены."""
    t, c, s, d = T.setup(tmp_path)
    before = T.load(c)
    fn(T.NOW, t, d, c, s)
    after = T.load(c)
    return ["ключ %s потерян или изменён" % k for k in before if after.get(k) != before[k]]


def position_problems(check_fn, tmp_path) -> list:
    t, c, s, d = T.reg(tmp_path)
    with t.open("a", encoding="utf-8") as fh:
        fh.write("Z9,другой лист,ф,п,зарегистрирована,12.11.2026 18:00:00\n")
    return ["чужая строка после наших пяти сломала проверку: %s" % b for b in check_fn(t, d, c)]


def later_key_problems(check_fn, tmp_path) -> list:
    """№ 178: поздняя регистрация другого листа не ломает проверку закрытого этапа."""
    t, c, s, d = T.reg(tmp_path)
    k = T.load(c)
    k["S.Z9.registered"] = dict(n=2000, n_wide=9000, registered_at="12.11.2026 18:30:00")
    T.dump(c, k)
    return ["поздний ключ сломал проверку: %s" % b for b in check_fn(t, d, c)]


def mtime_problems(check_fn, tmp_path) -> list:
    t, c, s, d = T.reg(tmp_path)
    d.mkdir()
    p = d / "b10f.parquet"
    p.write_bytes(b"x")
    ts = dt.datetime(2026, 11, 12, 17, 0, 0).timestamp()
    os.utime(p, (ts, ts))     # parquet старше регистрации (17:28:31)
    return ["registered_at позже parquet не замечено"] * (check_fn(t, d, c) == [])


def readonly_problems(check_fn, tmp_path) -> list:
    t, c, s, d = T.reg(tmp_path)
    d.mkdir()
    (d / "b10.parquet").write_bytes(b"x")
    snap = lambda: {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(tmp_path.rglob("*")) if p.is_file()}
    before = snap()
    check_fn(t, d, c)
    return ["check изменил файлы: %s" % sorted(set(snap().items()) ^ set(before.items()))] * (snap() != before)


def test_honest_detectors_are_clean(tmp_path):
    fs = (lambda p: refused_before_write(G.register, p), lambda p: late_registry_problems(G.register, p), n_problems, lambda p: merge_problems(G.register, p),
          lambda p: position_problems(G.check, p), lambda p: later_key_problems(G.check, p), lambda p: mtime_problems(G.check, p), lambda p: readonly_problems(G.check, p))
    for i, f in enumerate(fs):
        (tmp_path / str(i)).mkdir()
        assert f(tmp_path / str(i)) == []


def test_mut_registry_written_before_checkpoint_check_is_caught(tmp_path):
    def register(now, trials, b10_dir, ckpt, spec):
        with trials.open("a", encoding="utf-8", newline="") as fh:
            fh.write(pd.DataFrame([dict(zip(G.COLS, (*r, now))) for r in G.ROWS])[G.COLS].to_csv(index=False, header=False, lineterminator="\n"))
        return ORIG_REGISTER(now, trials, b10_dir, ckpt, spec)
    assert refused_before_write(register, tmp_path) != []


def test_mut_registry_after_forecast_is_not_refused_is_caught(tmp_path):     # № 30 / 174
    assert late_registry_problems(lambda now, t, d, c, s: ORIG_REGISTER(now, t, d / "пусто", c, s), tmp_path) != []


def test_mut_registry_written_even_if_parquet_exists_is_caught(tmp_path):     # № 30 / 174
    def register(now, t, d, c, s):
        with t.open("a", encoding="utf-8") as fh:
            fh.write("S-B10,x,y,z,w,%s\n" % now)
        return ORIG_REGISTER(now, t, d, c, s)
    assert late_registry_problems(register, tmp_path) != []


def test_mut_n_equals_row_count_is_caught(tmp_path, monkeypatch):     # № 103: N = числу строк реестра, а не базе из файла
    monkeypatch.setattr(G, "base_n", lambda cp: (len(G.ROWS), 2 * len(G.ROWS)))
    assert n_problems(tmp_path) != []


def test_mut_wrong_add_to_n_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ADD", 3)
    assert n_problems(tmp_path) != []


def test_mut_wrong_add_wide_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ADD_WIDE", 5)
    assert n_problems(tmp_path) != []


def test_mut_checkpoint_overwritten_by_one_key_is_caught(tmp_path):     # № 145
    def register(now, trials, b10_dir, ckpt, spec):
        ORIG_REGISTER(now, trials, b10_dir, ckpt, spec)
        T.dump(ckpt, {G.KEY: T.load(ckpt)[G.KEY]})
    assert merge_problems(register, tmp_path) != []


def test_mut_checkpoint_key_replaced_not_merged_with_stale_read_is_caught(tmp_path):     # № 145: слияние по устаревшему содержимому
    def register(now, trials, b10_dir, ckpt, spec):
        stale = T.load(ckpt)
        ORIG_REGISTER(now, trials, b10_dir, ckpt, spec)
        stale[G.KEY] = T.load(ckpt)[G.KEY]
        stale["x"] = 0
        T.dump(ckpt, stale)
    assert merge_problems(register, tmp_path) != []


def test_mut_check_by_position_of_last_five_rows_is_caught(tmp_path):     # № 164 / 166
    def check(trials=G.TRIALS, b10_dir=None, ckpt=G.CKPT):
        cur = G._read(trials)
        return [] if list(cur["id"].tail(5)) == list(G.IDS) else ["строки реестра: хвост ≠ нашим пяти"]
    assert position_problems(check, tmp_path) != []


def test_mut_check_n_max_over_all_registered_keys_is_caught(tmp_path):     # № 178
    def check(t, d, c):
        cp = T.load(c)
        n = max(v["n"] for k, v in cp.items() if k.startswith("S.") and k.endswith(".registered"))
        return [] if cp[G.KEY]["n"] == n else ["N ключа ≠ максимуму по всем S.*.registered"]
    assert later_key_problems(check, tmp_path) != []


def test_mut_check_ignores_parquet_mtime_is_caught(tmp_path):     # № 30
    assert mtime_problems(lambda t, d, c: ORIG_CHECK(t, d / "нет", c), tmp_path) != []


def test_mut_check_that_writes_is_caught(tmp_path):     # № 123
    def check(t, d, c):
        (tmp_path / "check.log").write_text("ok", encoding="utf-8")
        return ORIG_CHECK(t, d, c)
    assert readonly_problems(check, tmp_path) != []


def test_mut_check_rewrites_trials_or_checkpoint_is_caught(tmp_path):     # № 123
    def check_t(t, d, c):
        t.write_text(t.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        return ORIG_CHECK(t, d, c)

    def check_c(t, d, c):
        T.dump(c, json.loads(c.read_text(encoding="utf-8")) | {"S.B10.eval": dict(written_at="12.11.2026 23:00:00")})
        return ORIG_CHECK(t, d, c)
    assert readonly_problems(check_t, tmp_path) != []
    (tmp_path / "2").mkdir()
    assert readonly_problems(check_c, tmp_path / "2") != []
