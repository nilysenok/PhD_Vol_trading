"""S-T-REG (Ж-262, `S_T_SPEC.md` разд. 10, 11.2), тестировщик: регистратор `t_reg` — 5 строк одной записью, N = n_base + 5 / + 10 при C0 истинном, «не запускалось» и N без роста при ложном,
отказ ДО любой записи (parquet рядов, id уже есть, ключ уже есть, нет S.T.C0, нет S.*.registered, чужой формат), проверка по id, а не по позиции (№ 164 / 166), prior_sha256, слияние ключей (№ 145), `check` только читает (№ 123).
Всё через tmp: боевые ALL_TRIALS.csv, CHECKPOINT.json и T/ не пишутся. Мутации — `test_s18_t_reg_mut`."""
import datetime as dt
import hashlib
import json
import os

import pytest

from models_v2.s18 import t_reg as G

HEAD = "# реестр\nid,name,formula,params,status,registered_at\nY1,имя,формула,пар,зарегистрирована,10.11.2026 04:21:03\n"
NOW = "12.11.2026 22:30:00"
OTHER = {"S.RCD.registered": dict(n=858, n_wide=3421), "S.R.registered": dict(n=852, n_wide=3409), "S.A.registered": dict(n=831, n_wide=3367), "x": 1}


def dump(c, k):
    c.write_text(json.dumps(k, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def setup(tmp_path, c0=True, extra=None):
    t, c, s, d = tmp_path / "ALL_TRIALS.csv", tmp_path / "CHECKPOINT.json", tmp_path / "SPEC.md", tmp_path / "T"
    t.write_text(HEAD, encoding="utf-8")
    s.write_text("спека", encoding="utf-8")
    k = dict(OTHER)
    if c0 is not None:
        k[G.C0KEY] = dict(c0=c0, written_at="12.11.2026 22:00:00")
    dump(c, k | (extra or {}))
    return t, c, s, d


def reg(tmp_path, c0=True, now=NOW):
    t, c, s, d = setup(tmp_path, c0)
    G.register(now=now, trials=t, t_dir=d, ckpt=c, spec=s)
    return t, c, s, d


def key(c):
    return json.loads(c.read_text(encoding="utf-8"))[G.KEY]


def test_constants_and_ids():
    assert G.IDS == ("S-RCKT", "S-RCKTp", "S-RCKTs", "S-RCKT0", "S-RCDT") and (G.ADD, G.ADD_WIDE, G.KEY, G.C0KEY) == (5, 10, "S.T.registered", "S.T.C0")
    assert G.OUT == ("rckt", "rcktp", "rckts", "rckt0", "rcdt") and len(G.ROWS(True)) == 5


def test_c0_true_registers_five_rows_n_plus_5_and_10_known_answer(tmp_path, capsys):
    t, c, s, d = reg(tmp_path)
    assert G.check(t, d, c) == []
    k = key(c)
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"], k["c0"]) == (863, 3431, 858, 3421, 5, True)     # 858 + 5, 3421 + 10 (максимум по чужим ключам)
    txt = t.read_text(encoding="utf-8")
    assert txt.startswith(HEAD) and txt.count(NOW) == 5 and [ln.split(",")[0] for ln in txt.splitlines()[-5:]] == list(G.IDS)
    assert "кандидат на проверку" in txt and "не запускалось" not in txt
    assert "N = 863" in capsys.readouterr().out and not list(tmp_path.glob("*.tmp"))


def test_spec_example_n_868_and_3441_when_base_is_863_and_3431(tmp_path):     # разд. 10: 863 + 5 = 868; 3431 + 10 = 3441
    t, c, s, d = setup(tmp_path, extra={"S.RCD.registered": dict(n=863, n_wide=3431)})
    G.register(now=NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    assert (key(c)["n"], key(c)["n_wide"]) == (868, 3441) and G.check(t, d, c) == []


def test_c0_false_five_rows_not_run_and_n_does_not_grow(tmp_path):
    t, c, s, d = reg(tmp_path, c0=False)
    k = key(c)
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"], k["c0"]) == (858, 3421, 858, 3421, 5, False)
    lines = t.read_text(encoding="utf-8").splitlines()[-5:]
    assert all("не запускалось: условие C0 ложно (Ж-262)" in ln for ln in lines) and [ln.split(",")[0] for ln in lines] == list(G.IDS)
    assert "кандидат на проверку" not in t.read_text(encoding="utf-8") and G.check(t, d, c) == []


def test_c0_false_check_flags_n_grown_and_c0_true_flags_n_not_grown(tmp_path):
    t, c, s, d = reg(tmp_path, c0=False)
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.KEY]["n"] += 5
    dump(c, k)
    assert any(G.KEY in b for b in G.check(t, d, c))
    (tmp_path / "b").mkdir()
    t, c, s, d = reg(tmp_path / "b", c0=True)
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.KEY]["n"] -= 5
    k[G.KEY]["n_wide"] -= 10
    dump(c, k)
    assert any(G.KEY in b for b in G.check(t, d, c))


def test_status_must_follow_c0_key(tmp_path):
    t, c, s, d = reg(tmp_path, c0=True)
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.C0KEY]["c0"] = False     # C0 переписан после регистрации: статусы «кандидат» не соответствуют
    dump(c, k)
    assert any("статус" in b or G.KEY in b for b in G.check(t, d, c))
    t.write_text(t.read_text(encoding="utf-8").replace("кандидат на проверку", "не запускалось: условие C0 ложно (Ж-262)"), encoding="utf-8")
    k[G.C0KEY]["c0"] = True
    dump(c, k)
    assert any("статус" in b for b in G.check(t, d, c))


def test_n_base_ignores_own_old_key_and_takes_maximum_over_other_keys():
    assert G.base_n({"S.A.registered": dict(n=5, n_wide=50), "S.B.registered": dict(n=7, n_wide=40), G.KEY: dict(n=999, n_wide=9999)}) == (7, 50)
    with pytest.raises(SystemExit):
        G.base_n({"x": 1, "S.A.registered": "не словарь", G.KEY: dict(n=1, n_wide=1)})


def test_prior_rows_stay_bytewise_and_hash_is_recorded(tmp_path):
    t, c, s, d = reg(tmp_path)
    k = key(c)
    assert t.read_bytes()[: k["prior_bytes"]] == HEAD.encode("utf-8") and k["prior_sha256"] == hashlib.sha256(HEAD.encode("utf-8")).hexdigest()
    assert k["spec_sha256"] == hashlib.sha256(b"\xd1\x81\xd0\xbf\xd0\xb5\xd0\xba\xd0\xb0").hexdigest()
    t.write_text(t.read_text(encoding="utf-8").replace("формула,пар", "формула,ПАР", 1), encoding="utf-8")
    assert any("прежняя часть" in b for b in G.check(t, d, c))


def test_prior_without_final_newline_is_kept_bytewise(tmp_path):
    t, c, s, d = setup(tmp_path)
    t.write_text(HEAD.rstrip("\n"), encoding="utf-8")
    G.register(now=NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    assert t.read_bytes().startswith(HEAD.rstrip("\n").encode("utf-8")) and G.check(t, d, c) == []


def test_merge_keeps_other_keys_untouched_bytewise_values(tmp_path):     # № 145
    t, c, s, d = setup(tmp_path)
    before = json.loads(c.read_text(encoding="utf-8"))
    G.register(now=NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    after = json.loads(c.read_text(encoding="utf-8"))
    assert set(after) == set(before) | {G.KEY} and all(after[k] == before[k] for k in before)
    assert c.read_text(encoding="utf-8") == json.dumps(after, indent=1, sort_keys=True, ensure_ascii=False)


@pytest.mark.parametrize("name", ["rckt.parquet", "rcktp.parquet", "rckts.parquet", "rckt0.parquet", "rcdt.parquet"])
def test_registry_after_forecast_is_refused_and_nothing_written(tmp_path, name):     # № 30, T-M12
    t, c, s, d = setup(tmp_path)
    d.mkdir()
    (d / name).write_bytes(b"x")
    before = c.read_bytes()
    with pytest.raises(SystemExit, match="позже прогноза"):
        G.register(now=NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    assert t.read_text(encoding="utf-8") == HEAD and c.read_bytes() == before


def test_foreign_parquet_in_t_dir_is_not_a_forecast(tmp_path):
    t, c, s, d = setup(tmp_path)
    d.mkdir()
    (d / "labels.parquet").write_bytes(b"x")     # метки T-DATA — не ряд; регистрация допустима
    (d / "feat_t.parquet").write_bytes(b"x")
    assert G.register(now=NOW, trials=t, t_dir=d, ckpt=c, spec=s) == 5


def test_repeat_and_partial_registration_are_refused_before_any_write(tmp_path):
    t, c, s, d = reg(tmp_path)
    before_t, before_c = t.read_bytes(), c.read_bytes()
    with pytest.raises(SystemExit, match="уже зарегистрированы"):
        G.register(now="12.11.2026 22:31:00", trials=t, t_dir=d, ckpt=c, spec=s)
    assert t.read_bytes() == before_t and c.read_bytes() == before_c
    (tmp_path / "b").mkdir()
    u, c2, s2, d2 = setup(tmp_path / "b")
    u.write_text(HEAD + "S-RCKT0,a,b,c,d,10.11.2026 05:00:00\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="S-RCKT0"):
        G.register(now=NOW, trials=u, t_dir=d2, ckpt=c2, spec=s2)
    assert u.read_text(encoding="utf-8").count("S-RCDT") == 0


def test_existing_key_is_refused_before_any_write(tmp_path):
    t, c, s, d = setup(tmp_path, extra={G.KEY: dict(n=1, n_wide=1)})
    before = c.read_bytes()
    with pytest.raises(SystemExit, match="ключ"):
        G.register(now=NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    assert t.read_text(encoding="utf-8") == HEAD and c.read_bytes() == before


def test_no_c0_key_is_refused_before_any_write(tmp_path):     # порядок T-DATA → T-REG
    t, c, s, d = setup(tmp_path, c0=None)
    before = c.read_bytes()
    with pytest.raises(SystemExit, match="S.T.C0"):
        G.register(now=NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    assert t.read_text(encoding="utf-8") == HEAD and c.read_bytes() == before


@pytest.mark.parametrize("bad", ["да", None, 1, "true"])
def test_non_boolean_c0_is_refused_before_any_write(tmp_path, bad):
    t, c, s, d = setup(tmp_path)
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.C0KEY] = dict(c0=bad)
    dump(c, k)
    with pytest.raises(SystemExit):
        G.register(now=NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    assert t.read_text(encoding="utf-8") == HEAD


def test_checkpoint_without_s_keys_and_foreign_format_refused_before_any_write(tmp_path):
    t, c, s, d = setup(tmp_path)
    dump(c, {G.C0KEY: dict(c0=True), "x": 1})
    with pytest.raises(SystemExit):
        G.register(now=NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    assert t.read_text(encoding="utf-8") == HEAD
    c.write_text(json.dumps({"S.R.registered": dict(n=852, n_wide=3409), G.C0KEY: dict(c0=True)}, indent=4), encoding="utf-8")
    with pytest.raises(SystemExit, match="формат"):
        G.register(now=NOW, trials=t, t_dir=d, ckpt=c, spec=s)
    assert t.read_text(encoding="utf-8") == HEAD


def test_check_by_id_not_by_position(tmp_path):     # № 164 / 166
    t, c, s, d = reg(tmp_path)
    ok = t.read_text(encoding="utf-8")
    with t.open("a", encoding="utf-8") as fh:
        fh.write("Z9,другой лист,ф,п,зарегистрирована,12.11.2026 23:00:00\n")
    assert G.check(t, d, c) == []
    rows = ok.splitlines()[-5:]
    t.write_text(ok.replace(rows[2] + "\n", "").replace(rows[0] + "\n", rows[0] + "\nZ8,чужая,ф,п,з,12.11.2026 23:00:00\n"), encoding="utf-8")
    assert any("строк N1.6" in b for b in G.check(t, d, c))


def test_check_flags_missing_duplicate_and_unequal_time_rows(tmp_path):
    t, c, s, d = reg(tmp_path)
    ok = t.read_text(encoding="utf-8")
    row = [ln for ln in ok.splitlines() if ln.startswith("S-RCDT")][0]
    t.write_text(ok + row + "\n", encoding="utf-8")
    assert any("строк N1.6" in b for b in G.check(t, d, c))
    t.write_text(ok.replace(row, row.replace(NOW, "12.11.2026 22:30:01")), encoding="utf-8")
    assert any("registered_at не одна" in b for b in G.check(t, d, c))


@pytest.mark.parametrize("field,delta", [("n", 1), ("n_wide", -1), ("rows", 1), ("n_base", 1)])
def test_check_flags_wrong_numbers_in_key(tmp_path, field, delta):
    t, c, s, d = reg(tmp_path)
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.KEY][field] += delta
    dump(c, k)
    assert any(G.KEY in b for b in G.check(t, d, c))


def test_check_without_key_is_flagged(tmp_path):
    t, c, s, d = reg(tmp_path)
    k = json.loads(c.read_text(encoding="utf-8"))
    k.pop(G.KEY)
    dump(c, k)
    assert G.check(t, d, c) != []


def test_check_registered_at_before_earliest_parquet_and_before_eval_key(tmp_path):
    t, c, s, d = reg(tmp_path)
    d.mkdir()
    p = d / "rckt.parquet"
    p.write_bytes(b"x")
    ts = lambda h, m: dt.datetime(2026, 11, 12, h, m, 0).timestamp()
    os.utime(p, (ts(22, 31), ts(22, 31)))
    assert G.check(t, d, c) == []
    os.utime(p, (ts(22, 29), ts(22, 29)))     # ряд старше регистрации
    assert any("не раньше mtime" in b for b in G.check(t, d, c))
    os.utime(p, (ts(22, 31), ts(22, 31)))
    k = json.loads(c.read_text(encoding="utf-8"))
    k["S.T.eval"] = dict(written_at="12.11.2026 22:00:00")     # ключ оценки раньше регистрации
    dump(c, k)
    assert any("S.T.eval" in b for b in G.check(t, d, c))
    k["S.T.eval"] = dict(written_at="12.11.2026 23:00:00")
    dump(c, k)
    assert G.check(t, d, c) == []


def test_check_eval_key_earlier_than_registration_flagged_even_without_parquet(tmp_path):     # R.G1: раньше ключа S.T.eval
    t, c, s, d = reg(tmp_path)
    k = json.loads(c.read_text(encoding="utf-8"))
    k["S.T.eval"] = dict(written_at="12.11.2026 22:00:00")
    dump(c, k)
    assert any("S.T.eval" in b for b in G.check(t, d, c))


def test_check_changes_no_file_in_tmp(tmp_path):     # № 123
    t, c, s, d = reg(tmp_path)
    d.mkdir()
    (d / "rckt.parquet").write_bytes(b"x")
    snap = lambda: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(tmp_path.rglob("*")) if p.is_file()}
    before = snap()
    G.check(t, d, c)
    assert snap() == before
