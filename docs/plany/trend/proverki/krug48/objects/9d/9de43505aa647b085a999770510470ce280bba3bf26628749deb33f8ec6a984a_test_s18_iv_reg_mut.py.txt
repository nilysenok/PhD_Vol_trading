"""S-IV-REG, тестировщик: мутации реестра и порядка записи (mutations.md № 30, 123, 164 / 166; IV-M9, IV-M14). Подложенные реализации — копии порядка действий; детектор обязан быть непустым,
а на честной реализации — пустым. Всё через tmp."""
import datetime as dt
import hashlib
import json
import os

import pandas as pd
import pytest

from models_v2.s18 import iv_reg as G
import test_s18_iv_reg as T

ORIG_REGISTER, ORIG_CHECK = G.register, G.check


def late_registry_problems(fn, tmp_path) -> list:
    """Реестр позже прогноза: есть IV/*.parquet — регистрация обязана быть отказана, реестр не тронут (№ 30)."""
    t, c, s, d = T.setup(tmp_path)
    d.mkdir()
    (d / "iv.parquet").write_bytes(b"x")
    try:
        T.call(fn, now=T.NOW, trials=t, dir=d, ckpt=c, spec=s)
    except SystemExit:
        return ["реестр изменён"] * (t.read_text(encoding="utf-8") != T.HEAD)
    return ["регистрация допущена при готовом parquet"]


def no_syn_problems(fn, tmp_path) -> list:
    """Без ключа S.IV.SYN регистрация отказана до первой записи (IV-M14)."""
    t, c, s, d = T.setup(tmp_path, syn=None)
    before = c.read_bytes()
    try:
        T.call(fn, now=T.NOW, trials=t, dir=d, ckpt=c, spec=s)
    except SystemExit:
        return ["реестр или CHECKPOINT изменён до отказа"] * (t.read_text(encoding="utf-8") != T.HEAD or c.read_bytes() != before)
    return ["регистрация допущена без S.IV.SYN"]


def n_problems(tmp_path, syn=T.SYN_OK, want=(873, 3451)) -> list:
    t, c, s, d = T.reg(tmp_path, syn=syn)
    k = T.key(c)
    return ["N = %s, N_wide = %s вместо %s" % (k["n"], k["n_wide"], want)] * ((k["n"], k["n_wide"]) != want)


def order_problems(check_fn, tmp_path) -> list:
    """Регистрация раньше ключа S.IV.SYN (IV-M14): честная проверка обязана заметить."""
    t, c, s, d = T.reg(tmp_path)
    k = json.loads(c.read_text(encoding="utf-8"))
    k["S.IV.SYN"]["written_at"] = "13.11.2026 04:00:00"     # допуск посчитан позже регистрации
    T.dump(c, k)
    return ["регистрация раньше допуска не замечена"] * (T.call(check_fn, trials=t, dir=d, ckpt=c) == [])


def mtime_problems(check_fn, tmp_path) -> list:
    t, c, s, d = T.reg(tmp_path)
    d.mkdir()
    p = d / "ivc.parquet"
    p.write_bytes(b"x")
    ts = dt.datetime(2026, 11, 13, 3, 0, 0).timestamp()
    os.utime(p, (ts, ts))     # parquet старше регистрации (03:30:00)
    return ["registered_at позже parquet не замечено"] * (T.call(check_fn, trials=t, dir=d, ckpt=c) == [])


def readonly_problems(check_fn, tmp_path) -> list:
    t, c, s, d = T.reg(tmp_path)
    d.mkdir()
    (d / "iv.parquet").write_bytes(b"x")
    snap = lambda: {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(tmp_path.rglob("*")) if p.is_file()}
    before = snap()
    T.call(check_fn, trials=t, dir=d, ckpt=c)
    return ["check изменил файлы: %s" % sorted(set(snap().items()) ^ set(before.items()))] * (snap() != before)


def test_honest_detectors_are_clean(tmp_path):
    fs = (lambda p: late_registry_problems(G.register, p), lambda p: no_syn_problems(G.register, p), n_problems,
          lambda p: n_problems(p, T.SYN_NO, (868, 3441)), lambda p: order_problems(G.check, p), lambda p: mtime_problems(G.check, p), lambda p: readonly_problems(G.check, p))
    for i, f in enumerate(fs):
        (tmp_path / str(i)).mkdir()
        assert f(tmp_path / str(i)) == []


def test_mut_m14_registry_after_forecast_is_not_refused_is_caught(tmp_path):     # IV-M14, № 30
    assert late_registry_problems(lambda **kw: ORIG_REGISTER(**{**kw, "iv_dir": tmp_path / "пусто"}), tmp_path) != []


def test_mut_m14_registry_written_even_if_parquet_exists_is_caught(tmp_path):     # IV-M14
    def register(**kw):
        with kw["trials"].open("a", encoding="utf-8") as fh:
            fh.write("S-IV,x,y,z,w,%s\n" % kw["now"])
        return ORIG_REGISTER(**kw)
    assert late_registry_problems(register, tmp_path) != []


def test_mut_m14_registry_without_syn_key_is_caught(tmp_path):     # IV-M14
    def register(**kw):     # реестр дописан до проверки ключа допуска
        with kw["trials"].open("a", encoding="utf-8", newline="") as fh:
            fh.write(pd.DataFrame([dict(zip(G.COLS, (*r, kw["now"]))) for r in G.ROWS])[G.COLS].to_csv(index=False, header=False, lineterminator="\n"))
        return ORIG_REGISTER(**kw)
    assert no_syn_problems(register, tmp_path) != []


def test_mut_m14_registry_ignores_syn_and_registers_anyway_is_caught(tmp_path, monkeypatch):     # IV-M14: SYN не обязателен
    def register(**kw):
        k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
        k.setdefault("S.IV.SYN", dict(admitted=True))
        T.dump(kw["ckpt"], k)
        return ORIG_REGISTER(**kw)
    assert no_syn_problems(register, tmp_path) != []


def test_mut_m14_check_does_not_see_registry_before_syn_is_caught(tmp_path):     # IV-M14
    def check(trials=G.TRIALS, iv_dir=G.IV_DIR, ckpt=G.CKPT):
        return [b for b in ORIG_CHECK(trials, iv_dir, ckpt) if "S.IV.SYN" not in b]     # сравнение со временем допуска снято
    assert order_problems(check, tmp_path) != []


def test_mut_wrong_add_to_n_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ADD", 1)
    assert n_problems(tmp_path) != []


def test_mut_wrong_add_wide_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ADD_WIDE", 5)
    assert n_problems(tmp_path) != []


def test_mut_n_grows_when_admission_not_passed_is_caught(tmp_path):
    def register(**kw):
        k = json.loads(kw["ckpt"].read_text(encoding="utf-8"))
        k["S.IV.SYN"]["admitted"] = True     # допуск «починен»
        T.dump(kw["ckpt"], k)
        return ORIG_REGISTER(**kw)
    t, c, s, d = T.setup(tmp_path, syn=T.SYN_NO)
    T.call(register, now=T.NOW, trials=t, dir=d, ckpt=c, spec=s)
    assert T.key(c)["n"] != 868


def test_mut_check_by_position_of_last_five_rows_is_caught(tmp_path):     # № 164 / 166
    def check(trials=G.TRIALS, iv_dir=G.IV_DIR, ckpt=G.CKPT):
        cur = G._read(trials)
        return [] if list(cur["id"].tail(5)) == list(G.IDS) else ["строки реестра: хвост ≠ нашим пяти"]
    t, c, s, d = T.reg(tmp_path)
    with t.open("a", encoding="utf-8") as fh:
        fh.write("Z9,другой лист,ф,п,зарегистрирована,13.11.2026 04:00:00\n")
    assert T.call(check, trials=t, dir=d, ckpt=c) != [] and T.check(t, d, c) == []


def test_mut_check_ignores_parquet_mtime_is_caught(tmp_path):     # № 30
    assert mtime_problems(lambda trials, iv_dir, ckpt: ORIG_CHECK(trials, iv_dir / "нет", ckpt), tmp_path) != []


def test_mut_check_ignores_status_vs_admission_is_caught(tmp_path):
    t, c, s, d = T.reg(tmp_path, syn=T.SYN_NO)
    t.write_text(t.read_text(encoding="utf-8").replace(G.NOT_RUN, "кандидат на проверку"), encoding="utf-8")
    assert T.check(t, d, c) != []     # строки «пройден» при непройденном допуске: замечание (и prior не затронут)


@pytest.mark.parametrize("how", ["write", "rewrite_trials", "rewrite_ckpt"])
def test_mut_m9_check_that_writes_is_caught(tmp_path, how):     # IV-M9, № 123
    def check(trials, iv_dir, ckpt):
        if how == "write":
            (tmp_path / "check.log").write_text("ok", encoding="utf-8")
        elif how == "rewrite_trials":
            trials.write_text(trials.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        else:
            ckpt.write_text(ckpt.read_text(encoding="utf-8") + " ", encoding="utf-8")
        return ORIG_CHECK(trials, iv_dir, ckpt)
    assert readonly_problems(check, tmp_path) != []
