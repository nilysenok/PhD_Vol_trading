"""S-IV-REG (Ж-266; `S_IV_SPEC.md` разд. 10), тестировщик: регистратор `iv_reg` — 5 строк одной записью ПОСЛЕ ключа `S.IV.SYN`, до выходов IV (№ 30),
допуск не пройден ⇒ «не запускалось», N не растёт; N из файла (+5 / +10); прежние строки побайтно; проверка по id, не по позиции (№ 164 / 166); слияние ключа не трогает чужие (№ 145); `check` только читает (№ 123).
Всё через tmp: боевые реестр, CHECKPOINT и IV/ не пишутся. Мутации — `test_s18_iv_reg_mut`. API по образцу `rd_reg`; имя параметра каталога выходов находится по сигнатуре."""
import hashlib
import inspect
import json

import pytest

from models_v2.s18 import iv_reg as G

HEAD = "# реестр\nid,name,formula,params,status,registered_at\nY1,имя,формула,пар,зарегистрирована,10.11.2026 04:21:03\n"
NOW = "13.11.2026 03:30:00"
IDS5 = ("S-IV", "S-IVC", "S-IVL", "S-IVP", "S-IVF")
SYN_OK = dict(a=True, v=True, admitted=True, written_at="13.11.2026 03:00:00")
SYN_NO = dict(a=False, v=True, admitted=False, written_at="13.11.2026 03:00:00")


def call(fn, **kw):
    """Вызов с именами параметров из сигнатуры: dir → любой параметр с «dir» в имени."""
    if "dir" in kw:
        kw["iv_dir"] = kw.pop("dir")
    if not any(p.kind == p.VAR_KEYWORD for p in inspect.signature(fn).parameters.values()):
        kw = {k: v for k, v in kw.items() if k in inspect.signature(fn).parameters}
    return fn(**kw)


def dump(c, k):
    c.write_text(json.dumps(k, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def setup(tmp_path, n=868, nw=3441, syn=SYN_OK):
    t, c, s, d = tmp_path / "ALL_TRIALS.csv", tmp_path / "CHECKPOINT.json", tmp_path / "SPEC.md", tmp_path / "IV"
    t.write_text(HEAD, encoding="utf-8")
    s.write_text("спека", encoding="utf-8")
    k = {"S.T.registered": dict(n=n, n_wide=nw), "S.A.registered": dict(n=831, n_wide=3367), "x": 1}
    if syn is not None:
        k["S.IV.SYN"] = dict(syn)
    dump(c, k)
    return t, c, s, d


def register(t, c, s, d, now=NOW):
    return call(G.register, now=now, trials=t, dir=d, ckpt=c, spec=s)


def check(t, d, c):
    return call(G.check, trials=t, dir=d, ckpt=c)


def reg(tmp_path, **kw):
    t, c, s, d = setup(tmp_path, **kw)
    register(t, c, s, d)
    return t, c, s, d


def key(c):
    return json.loads(c.read_text(encoding="utf-8"))[G.KEY]


def test_admitted_registers_five_rows_one_time_n_plus_5_and_10(tmp_path):
    t, c, s, d = reg(tmp_path)
    assert G.IDS == IDS5 and (G.ADD, G.ADD_WIDE, G.KEY) == (5, 10, "S.IV.registered") and check(t, d, c) == []
    k = json.loads(c.read_text(encoding="utf-8"))
    assert (k[G.KEY]["n"], k[G.KEY]["n_wide"], k[G.KEY]["rows"], k[G.KEY]["n_base"]) == (873, 3451, 5, 868)
    assert k["x"] == 1 and k["S.IV.SYN"] == SYN_OK and set(k) == {"S.T.registered", "S.A.registered", "S.IV.SYN", "x", G.KEY}
    txt = t.read_text(encoding="utf-8")
    assert txt.startswith(HEAD) and txt.count(NOW) == 5 and [ln.split(",")[0] for ln in txt.splitlines()[-5:]] == list(IDS5)
    assert "не запускалось" not in txt and not list(tmp_path.glob("*.tmp"))


def test_admission_not_passed_rows_not_run_and_n_does_not_grow(tmp_path):
    t, c, s, d = reg(tmp_path, syn=SYN_NO)
    k = key(c)
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"]) == (868, 3441, 868, 3441, 5) and check(t, d, c) == []
    rows = t.read_text(encoding="utf-8").splitlines()[-5:]
    assert [r.split(",")[0] for r in rows] == list(IDS5) and all("не запускалось" in r and NOW in r for r in rows)


def test_admission_mixed_a_true_v_false_is_not_admitted(tmp_path):     # допуск = (а) ∧ (в); поле admitted — итог
    t, c, s, d = reg(tmp_path, syn=dict(a=True, v=False, admitted=False, written_at="13.11.2026 03:00:00"))
    assert key(c)["n"] == 868 and "не запускалось" in t.read_text(encoding="utf-8")


def test_n_follows_current_file_value_and_ignores_own_old_key(tmp_path):
    t, c, s, d = setup(tmp_path, n=900, nw=3500)
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.KEY] = dict(n=999, n_wide=9999)
    assert G.base_n(k) == (900, 3500)
    k.pop(G.KEY)
    dump(c, k)
    register(t, c, s, d)
    assert (key(c)["n"], key(c)["n_wide"]) == (905, 3510)


def test_base_n_refuses_without_s_keys_and_takes_maximum():
    with pytest.raises(SystemExit):
        G.base_n({"x": 1, "S.A.registered": "не словарь"})
    assert G.base_n({"S.A.registered": dict(n=5, n_wide=50), "S.B.registered": dict(n=7, n_wide=40)}) == (7, 50)


def test_prior_rows_stay_bytewise_and_hash_is_recorded(tmp_path):
    t, c, s, d = reg(tmp_path)
    k = key(c)
    assert t.read_bytes()[: k["prior_bytes"]] == HEAD.encode("utf-8") and k["prior_sha256"] == hashlib.sha256(HEAD.encode("utf-8")).hexdigest()
    t.write_text(t.read_text(encoding="utf-8").replace("формула,пар", "формула,ПАР", 1), encoding="utf-8")
    assert any("прежняя часть" in b for b in check(t, d, c))


def test_merge_keeps_foreign_keys_written_between_read_and_write_and_spec_sha(tmp_path):     # № 145
    t, c, s, d = reg(tmp_path)
    k = json.loads(c.read_text(encoding="utf-8"))
    assert k["S.T.registered"] == dict(n=868, n_wide=3441) and k["S.A.registered"] == dict(n=831, n_wide=3367) and k["S.IV.SYN"] == SYN_OK
    assert key(c)["spec_sha256"] == hashlib.sha256(b"\xd1\x81\xd0\xbf\xd0\xb5\xd0\xba\xd0\xb0").hexdigest() and key(c)["registered_at"] == NOW


@pytest.mark.parametrize("name", ["iv.parquet", "ivc.parquet", "ivl.parquet", "ivp.parquet", "ivf.parquet", "other.parquet"])
def test_registry_after_forecast_is_refused_and_nothing_written(tmp_path, name):     # № 30
    t, c, s, d = setup(tmp_path)
    d.mkdir()
    (d / name).write_bytes(b"x")
    before = c.read_bytes()
    with pytest.raises(SystemExit):
        register(t, c, s, d)
    assert t.read_text(encoding="utf-8") == HEAD and c.read_bytes() == before


def test_without_syn_key_is_refused_before_any_write(tmp_path):     # IV-M14: реестр только после допуска
    t, c, s, d = setup(tmp_path, syn=None)
    before = c.read_bytes()
    with pytest.raises(SystemExit):
        register(t, c, s, d)
    assert t.read_text(encoding="utf-8") == HEAD and c.read_bytes() == before


def test_repeat_and_partial_registration_are_refused(tmp_path):
    t, c, s, d = reg(tmp_path)
    after = t.read_bytes()
    with pytest.raises(SystemExit):
        register(t, c, s, d, now="13.11.2026 03:31:00")
    assert t.read_bytes() == after
    (tmp_path / "b").mkdir()
    u, c2, s2, d2 = setup(tmp_path / "b")
    u.write_text(HEAD + "S-IVP,a,b,c,d,10.11.2026 05:00:00\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="S-IVP"):
        register(u, c2, s2, d2)
    assert u.read_text(encoding="utf-8").count("S-IV,") == 0


def test_existing_key_is_refused_before_any_write(tmp_path):
    t, c, s, d = setup(tmp_path)
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.KEY] = dict(n=1, n_wide=1)
    dump(c, k)
    before = c.read_bytes()
    with pytest.raises(SystemExit):
        register(t, c, s, d)
    assert t.read_text(encoding="utf-8") == HEAD and c.read_bytes() == before


def test_foreign_checkpoint_format_and_no_s_keys_refused_before_any_write(tmp_path):
    t, c, s, d = setup(tmp_path)
    c.write_text(json.dumps({"S.T.registered": dict(n=868, n_wide=3441), "S.IV.SYN": SYN_OK}, indent=4), encoding="utf-8")
    with pytest.raises(SystemExit):
        register(t, c, s, d)
    dump(c, {"x": 1, "S.IV.SYN": SYN_OK})
    with pytest.raises(SystemExit):
        register(t, c, s, d)
    assert t.read_text(encoding="utf-8") == HEAD


def test_check_by_id_not_by_position(tmp_path):
    t, c, s, d = reg(tmp_path)
    ok = t.read_text(encoding="utf-8")
    with t.open("a", encoding="utf-8") as fh:
        fh.write("Z9,другой лист,ф,п,зарегистрирована,13.11.2026 04:00:00\n")
    assert check(t, d, c) == []
    rows = ok.splitlines()[-5:]
    t.write_text(ok.replace(rows[2] + "\n", "").replace(rows[0] + "\n", rows[0] + "\nZ8,чужая,ф,п,з,13.11.2026 04:00:00\n"), encoding="utf-8")
    assert check(t, d, c) != []


def test_check_flags_duplicate_and_unequal_time_rows(tmp_path):
    t, c, s, d = reg(tmp_path)
    ok = t.read_text(encoding="utf-8")
    ivf = [ln for ln in ok.splitlines() if ln.startswith("S-IVF")][0]
    t.write_text(ok + ivf + "\n", encoding="utf-8")
    assert check(t, d, c) != []
    t.write_text(ok.replace(ivf, ivf.replace(NOW, "13.11.2026 03:30:01")), encoding="utf-8")
    assert any("registered_at не одна" in b for b in check(t, d, c))


@pytest.mark.parametrize("field,delta", [("n", 1), ("n_wide", -1), ("rows", 1)])
def test_check_flags_wrong_n_in_key(tmp_path, field, delta):
    t, c, s, d = reg(tmp_path)
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.KEY][field] += delta
    dump(c, k)
    assert check(t, d, c) != []


def test_check_not_admitted_key_with_n_plus_5_is_flagged(tmp_path):     # при непройденном допуске N обязан равняться n_base
    t, c, s, d = reg(tmp_path, syn=SYN_NO)
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.KEY].update(n=873, n_wide=3451)
    dump(c, k)
    assert check(t, d, c) != []


def test_check_readonly_changes_no_file_in_tmp(tmp_path):     # № 123
    t, c, s, d = reg(tmp_path)
    d.mkdir()
    (d / "iv.parquet").write_bytes(b"x")
    snap = lambda: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(tmp_path.rglob("*")) if p.is_file()}
    before = snap()
    check(t, d, c)
    assert snap() == before
