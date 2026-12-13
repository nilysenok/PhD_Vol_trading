"""S-B10-IMPL-3 (Ж-260; `S_B10_SPEC.md`, разд. 10.4 / 11.1), тестировщик: регистратор `b10_reg` — 5 строк одной записью, N из файла (+5 / +10), реестр до прогноза (№ 30),
прежние строки побайтно, проверка по id, а не по позиции (№ 164 / 166), N своего ключа, а не максимум по всем (№ 178), слияние ключей CHECKPOINT (№ 145), `check` только читает (№ 123).
Всё через tmp: боевые реестр, CHECKPOINT и B10/ не пишутся (№ 145). Мутации — `test_s18_b10_reg_mut`. API по образцу `rd_reg`, позиционные аргументы (now, trials, b10_dir, ckpt, spec)."""
import datetime as dt
import hashlib
import json
import os

import pytest

from models_v2.s18 import b10_reg as G

HEAD = "# реестр\nid,name,formula,params,status,registered_at\nY1,имя,формула,пар,зарегистрирована,10.11.2026 04:21:03\n"
NOW = "12.11.2026 17:28:31"
IDS = ("S-B10", "S-B10P", "S-B10F", "S-B10C", "S-B10S")


def dump(c, k):
    c.write_text(json.dumps(k, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def load(c):
    return json.loads(c.read_text(encoding="utf-8"))


def setup(tmp_path, n=858, nw=3421):
    t, c, s, d = tmp_path / "ALL_TRIALS.csv", tmp_path / "CHECKPOINT.json", tmp_path / "SPEC.md", tmp_path / "B10"
    t.write_text(HEAD, encoding="utf-8")
    s.write_text("спека", encoding="utf-8")
    dump(c, {"S.RCD.registered": dict(n=n, n_wide=nw), "S.R.registered": dict(n=852, n_wide=3409), "x": 1})
    return t, c, s, d


def reg(tmp_path, **kw):
    t, c, s, d = setup(tmp_path, **kw)
    G.register(NOW, t, d, c, s)
    return t, c, s, d


def test_registers_five_rows_one_time_n_863_and_3431_from_file(tmp_path, capsys):
    t, c, s, d = reg(tmp_path)
    assert G.check(t, d, c) == [] and tuple(G.IDS) == IDS and (G.ADD, G.ADD_WIDE, G.KEY) == (5, 10, "S.B10.registered")
    k = load(c)
    assert (k[G.KEY]["n"], k[G.KEY]["n_wide"], k[G.KEY]["rows"], k[G.KEY]["n_base"]) == (863, 3431, 5, 858)
    assert k["x"] == 1 and k["S.RCD.registered"] == dict(n=858, n_wide=3421) and set(k) == {"S.RCD.registered", "S.R.registered", "x", G.KEY}     # слияние, а не перезапись (№ 145)
    txt = t.read_text(encoding="utf-8")
    assert txt.startswith(HEAD) and txt.count(NOW) == 5 and [ln.split(",")[0] for ln in txt.splitlines()[-5:]] == list(IDS)
    assert "N = 863" in capsys.readouterr().out and not list(tmp_path.glob("*.tmp"))


def test_n_is_current_file_value_plus_five_and_ignores_own_old_key(tmp_path):
    t, c, s, d = setup(tmp_path, n=900, nw=3500)
    k = load(c)
    k[G.KEY] = dict(n=999, n_wide=9999)
    assert G.base_n(k) == (900, 3500)
    k.pop(G.KEY)
    dump(c, k)
    G.register(NOW, t, d, c, s)
    assert (load(c)[G.KEY]["n"], load(c)[G.KEY]["n_wide"]) == (905, 3510)


def test_base_n_refuses_without_s_keys_and_takes_maximum():
    with pytest.raises(SystemExit):
        G.base_n({"x": 1, "S.A.registered": "не словарь"})
    assert G.base_n({"S.A.registered": dict(n=5, n_wide=50), "S.B.registered": dict(n=7, n_wide=40)}) == (7, 50)


def test_prior_rows_stay_bytewise_and_hash_is_recorded(tmp_path):
    t, c, s, d = reg(tmp_path)
    k = load(c)[G.KEY]
    assert t.read_bytes()[: k["prior_bytes"]] == HEAD.encode("utf-8") and k["prior_sha256"] == hashlib.sha256(HEAD.encode("utf-8")).hexdigest()
    t.write_text(t.read_text(encoding="utf-8").replace("формула,пар", "формула,ПАР", 1), encoding="utf-8")
    assert any("прежняя часть" in b for b in G.check(t, d, c))


@pytest.mark.parametrize("name", ["b10.parquet", "b10p.parquet", "b10f.parquet", "b10c.parquet", "b10s.parquet", "restarts.parquet"])
def test_registry_after_forecast_is_refused_and_nothing_written(tmp_path, name):     # № 30
    t, c, s, d = setup(tmp_path)
    d.mkdir()
    (d / name).write_bytes(b"x")
    before = c.read_bytes()
    with pytest.raises(SystemExit, match="позже прогноза"):
        G.register(NOW, t, d, c, s)
    assert t.read_text(encoding="utf-8") == HEAD and c.read_bytes() == before


def test_repeat_and_partial_registration_are_refused(tmp_path):
    t, c, s, d = reg(tmp_path)
    with pytest.raises(SystemExit, match="уже зарегистрированы"):
        G.register("12.11.2026 17:29:00", t, d, c, s)
    (tmp_path / "b").mkdir()
    u, c2, s2, d2 = setup(tmp_path / "b")
    u.write_text(HEAD + "S-B10C,a,b,c,d,10.11.2026 05:00:00\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="S-B10C"):
        G.register(NOW, u, d2, c2, s2)
    assert u.read_text(encoding="utf-8").count("S-B10P") == 0


def test_foreign_checkpoint_format_or_no_s_keys_or_old_key_refused_before_any_write(tmp_path):
    t, c, s, d = setup(tmp_path)
    c.write_text(json.dumps({"S.RCD.registered": dict(n=858, n_wide=3421)}, indent=4), encoding="utf-8")
    with pytest.raises(SystemExit, match="формат"):
        G.register(NOW, t, d, c, s)
    dump(c, {"x": 1})
    before = c.read_bytes()
    with pytest.raises(SystemExit):
        G.register(NOW, t, d, c, s)
    k = {"S.RCD.registered": dict(n=858, n_wide=3421), G.KEY: dict(n=1, n_wide=1)}
    dump(c, k)
    with pytest.raises(SystemExit, match="ключ"):
        G.register(NOW, t, d, c, s)
    assert t.read_text(encoding="utf-8") == HEAD and before == b'{\n "x": 1\n}'


def test_check_by_id_not_by_position(tmp_path):
    t, c, s, d = reg(tmp_path)
    ok = t.read_text(encoding="utf-8")
    with t.open("a", encoding="utf-8") as fh:
        fh.write("Z9,другой лист,ф,п,зарегистрирована,12.11.2026 18:00:00\n")
    assert G.check(t, d, c) == []
    rows = ok.splitlines()[-5:]
    t.write_text(ok.replace(rows[3] + "\n", "").replace(rows[0] + "\n", rows[0] + "\nZ8,чужая,ф,п,з,12.11.2026 18:00:00\n"), encoding="utf-8")
    assert any("S-B10" in b for b in G.check(t, d, c))


def test_check_flags_missing_duplicate_and_unequal_time_rows(tmp_path):
    t, c, s, d = reg(tmp_path)
    ok = t.read_text(encoding="utf-8")
    row = [ln for ln in ok.splitlines() if ln.startswith("S-B10F")][0]
    t.write_text(ok + row + "\n", encoding="utf-8")
    assert any("S-B10" in b for b in G.check(t, d, c))
    t.write_text(ok.replace(row, row.replace(NOW, "12.11.2026 17:28:32")), encoding="utf-8")
    assert any("registered_at не одна" in b for b in G.check(t, d, c))


@pytest.mark.parametrize("field,delta", [("n", 1), ("n_wide", -1), ("rows", 1)])
def test_check_flags_wrong_n_in_key(tmp_path, field, delta):
    t, c, s, d = reg(tmp_path)
    k = load(c)
    k[G.KEY][field] += delta
    dump(c, k)
    assert any("ключ" in b for b in G.check(t, d, c))


def test_check_n_is_own_key_later_keys_do_not_matter_n178(tmp_path):
    t, c, s, d = reg(tmp_path)
    k = load(c)
    k["S.Z9.registered"] = dict(n=2000, n_wide=9000, registered_at="12.11.2026 18:30:00")     # более поздняя регистрация другого листа
    dump(c, k)
    assert G.check(t, d, c) == []


def test_check_registered_at_before_earliest_parquet_and_before_eval_key(tmp_path):
    t, c, s, d = reg(tmp_path)
    d.mkdir()
    p = d / "b10c.parquet"
    p.write_bytes(b"x")
    ts = lambda h, m: dt.datetime(2026, 11, 12, h, m, 0).timestamp()
    os.utime(p, (ts(17, 29), ts(17, 29)))
    assert G.check(t, d, c) == []
    os.utime(p, (ts(17, 28), ts(17, 28)))     # parquet старше регистрации
    assert any("не раньше mtime" in b for b in G.check(t, d, c))
    os.utime(p, (ts(17, 29), ts(17, 29)))
    k = load(c)
    k["S.B10.eval"] = dict(written_at="12.11.2026 17:00:00")
    dump(c, k)
    assert any("S.B10.eval" in b for b in G.check(t, d, c))
    k["S.B10.eval"] = dict(written_at="12.11.2026 18:00:00")
    dump(c, k)
    assert G.check(t, d, c) == []


def test_require_refuses_unregistered_id_and_accepts_registered(tmp_path):
    t, c, s, d = setup(tmp_path)
    with pytest.raises(SystemExit, match="реестр до прогноза"):
        G.require("S-B10", t)
    G.register(NOW, t, d, c, s)
    for i in IDS:
        G.require(i, t)
    with pytest.raises(SystemExit):
        G.require("S-B10-НЕТ", t)


def test_check_changes_no_file_in_tmp(tmp_path):     # № 123
    t, c, s, d = reg(tmp_path)
    d.mkdir()
    (d / "b10.parquet").write_bytes(b"x")
    snap = lambda: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(tmp_path.rglob("*")) if p.is_file()}
    before = snap()
    G.check(t, d, c)
    assert snap() == before
