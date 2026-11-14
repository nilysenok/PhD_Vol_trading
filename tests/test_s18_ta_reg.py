"""S-TA-REG (Ж-269; `S_TA_SPEC.md` разд. 9; R.G1), тестировщик: регистратор `ta_reg` — 4 строки одной меткой ПОСЛЕ `S.TA.SYN` и до выходов ta/tac/tax/tap (№ 30); допуск не пройден ⇒ «не запускалось»,
N не растёт; N из файла (+4 / +8, база — максимум по `S.*.registered`, свой ключ не считается — № 178); прежние строки побайтно; проверка по id, не по позиции (№ 164); слияние ключа не трогает чужие (№ 145);
`check` и CLI `--check` только читают (№ 123, TA-M10). Всё через tmp. Мутации — `test_s18_ta_reg_mut`."""
import datetime as dt
import json
import os

import pytest

import test_s18_ta_reg_h as H
from test_s18_ta_reg_h import G, untouched  # noqa: F401


def test_admitted_registers_four_rows_one_time_n_877_3459_and_keeps_other_keys(tmp_path):
    t, c, s, d = H.reg(tmp_path)
    assert G.IDS == H.IDS and (G.ADD, G.ADD_WIDE, G.KEY, G.SYN) == (4, 8, "S.TA.registered", "S.TA.SYN") and G.check(t, d, c, s) == []
    k = json.loads(c.read_text(encoding="utf-8"))
    kk = k[G.KEY]
    assert (kk["n"], kk["n_wide"], kk["n_base"], kk["n_wide_base"], kk["rows"], kk["syn"], kk["registered_at"]) == (877, 3459, 873, 3451, 4, True, H.NOW)
    assert kk["spec_sha256"] == H.sha(s) and kk["prior_sha256"] == __import__("hashlib").sha256(H.HEAD.encode()).hexdigest() and kk["prior_bytes"] == len(H.HEAD.encode())
    assert k["x"] == 1 and k["S.TA.SYN"] == H.SYN_OK and set(k) == {"S.AM.registered", "S.A.registered", "S.TA.SYN", "x", G.KEY}
    txt = t.read_text(encoding="utf-8")
    assert txt.startswith(H.HEAD) and txt.count(H.NOW) == 4 and [ln.split(",")[0] for ln in txt.splitlines()[-4:]] == list(H.IDS)
    assert "не запускалось" not in txt and not list(tmp_path.glob("*.tmp")) and not list(tmp_path.rglob("*.json.tmp"))


def test_admission_not_passed_rows_not_run_and_n_does_not_grow(tmp_path):
    t, c, s, d = H.reg(tmp_path, syn=H.SYN_NO)
    k = H.key(c)
    assert (k["n"], k["n_wide"], k["n_base"], k["n_wide_base"], k["rows"], k["syn"]) == (873, 3451, 873, 3451, 4, False) and G.check(t, d, c, s) == []
    rows = t.read_text(encoding="utf-8").splitlines()[-4:]
    assert [r.split(",")[0] for r in rows] == list(H.IDS) and all("не запускалось: допуск TA-SYN не пройден (Ж-269)" in r and H.NOW in r for r in rows)


def test_admission_c_false_without_field_admitted_is_not_admitted(tmp_path):
    t, c, s, d = H.reg(tmp_path, syn=dict(a=True, b=True, c=False, written_at="14.11.2026 12:00:00"))
    assert H.key(c)["n"] == 873 and "не запускалось" in t.read_text(encoding="utf-8")


def test_admission_abc_true_without_field_admitted_is_admitted(tmp_path):
    t, c, s, d = H.reg(tmp_path, syn=dict(a=True, b=True, c=True, written_at="14.11.2026 12:00:00"))
    assert H.key(c)["n"] == 877


@pytest.mark.parametrize("syn,want", [(None, None), ({}, None), ({"a": True, "b": True}, None), ({"admitted": True}, True), ({"admitted": False}, False),
                                      ({"admitted": False, "a": True, "b": True, "c": True}, False), ({"admitted": True, "a": False, "b": False, "c": False}, True),
                                      ({"a": True, "b": True, "c": True}, True), ({"a": True, "b": False, "c": True}, False), ("x", None)])
def test_admitted_known_answers(syn, want):
    assert G.admitted(syn) is want


def test_base_n_is_max_over_other_registered_keys_ignores_own_and_refuses_empty():     # № 178
    k = {"S.A.registered": dict(n=831, n_wide=3367), "S.AM.registered": dict(n=873, n_wide=3451), G.KEY: dict(n=9999, n_wide=99999), "S.Z.registered": dict(n=5), "S.T.eval": dict(n=2000, n_wide=2000)}
    assert G.base_n(k) == (873, 3451)     # без n_wide ключ не учитывается; не *.registered не учитывается; свой ключ — нет
    with pytest.raises(SystemExit, match="N не определить"):
        G.base_n({"x": 1, G.KEY: dict(n=1, n_wide=1)})


def test_n_follows_current_file_value_when_another_sheet_registered_earlier(tmp_path):
    t, c, s, d = H.reg(tmp_path, n=900, nw=3500)
    assert (H.key(c)["n"], H.key(c)["n_wide"], H.key(c)["n_base"]) == (904, 3508, 900)


def test_rows_equal_spec_table_section_9():
    """Известный ответ: ROWS (id, name, formula, params, status) = таблица разд. 9 спецификации, дословно."""
    sec = G.SPEC.read_text(encoding="utf-8").split("## 9.")[1].split("## 10.")[0]
    lines = [ln for ln in sec.splitlines() if ln.startswith("| S-TA")]
    cells = [tuple(x.strip() for x in ln.strip().strip("|").split("|")) for ln in lines]
    assert len(cells) == 4 and [tuple(r) for r in G.ROWS] == cells
    assert [r[:4] for r in G.ROWS_NO] == [r[:4] for r in G.ROWS] and all(r[4] == G.NOT_RUN for r in G.ROWS_NO)


def test_register_prints_n_base_and_returns_four(tmp_path, capsys):
    t, c, s, d = H.setup(tmp_path)
    assert G.register(now=H.NOW, trials=t, ta_dir=d, ckpt=c, spec=s) == 4
    assert "n_base = 873, n_wide_base = 3451; N = 877, N_wide = 3459" in capsys.readouterr().out


def test_prior_part_is_byte_identical_and_newline_added_when_missing(tmp_path):
    head = H.HEAD.rstrip("\n")
    t, c, s, d = H.reg(tmp_path, head=head)
    raw = t.read_bytes()
    assert raw.startswith(head.encode() + b"\n" + b"S-TA,") and H.key(c)["prior_bytes"] == len(head.encode()) and G.check(t, d, c, s) == []


def test_only_inputs_in_ta_dir_do_not_block_registration(tmp_path):     # входные файлы каталога — не прогноз
    t, c, s, d = H.setup(tmp_path)
    d.mkdir()
    for n in ("inputs.parquet", "feat_ta.parquet"):
        (d / n).write_bytes(b"x")
    G.register(now=H.NOW, trials=t, ta_dir=d, ckpt=c, spec=s)
    assert G.check(t, d, c, s) == [] and H.key(c)["n"] == 877


def test_outs_are_the_four_forecast_files():
    assert tuple(G.OUTS) == ("ta.parquet", "tac.parquet", "tax.parquet", "tap.parquet")


@pytest.mark.parametrize("case", ["parquet_" + n for n in ("ta.parquet", "tac.parquet", "tax.parquet", "tap.parquet")] + ["dup_id", "key_exists", "no_syn", "bad_format", "no_base"])
def test_refusal_before_any_write(tmp_path, case):
    assert H.refusal_problems(G, tmp_path, case) == []


def test_repeat_registration_is_refused_and_changes_nothing(tmp_path):
    t, c, s, d = H.reg(tmp_path)
    before = H.snap(tmp_path)
    with pytest.raises(SystemExit, match="уже зарегистрированы"):
        G.register(now="14.11.2026 13:00:00", trials=t, ta_dir=d, ckpt=c, spec=s)
    assert H.snap(tmp_path) == before


def test_require_refuses_missing_id_and_passes_registered(tmp_path):
    t, c, s, d = H.reg(tmp_path)
    for i in H.IDS:
        G.require(i, t)
    with pytest.raises(SystemExit, match="нет в реестре"):
        G.require("S-TAZ", t)
    with pytest.raises(SystemExit, match="нет в реестре"):
        G.require("S-TA", tmp_path / "нет_реестра.csv")


def _dump_edit(c, f):
    k = json.loads(c.read_text(encoding="utf-8"))
    f(k)
    H.dump(c, k)


def _tamper(kind, t, c, s, d):
    txt = t.read_text(encoding="utf-8")
    if kind == "syn_later":
        _dump_edit(c, lambda k: k["S.TA.SYN"].update(written_at="14.11.2026 13:00:00"))
    elif kind == "parquet_older":
        d.mkdir()
        (d / "tap.parquet").write_bytes(b"x")
        ts = dt.datetime(2026, 11, 14, 12, 0, 0).timestamp()
        os.utime(d / "tap.parquet", (ts, ts))
    elif kind == "eval_older":
        _dump_edit(c, lambda k: k.update({"S.TA.eval": dict(written_at="14.11.2026 12:10:00")}))
    elif kind == "prior_changed":
        t.write_text(txt.replace("Y1,имя", "Y2,имя"), encoding="utf-8")
    elif kind == "spec_changed":
        s.write_text("иная спека", encoding="utf-8")
    elif kind == "split_time":
        t.write_text(txt.replace(H.NOW, "14.11.2026 12:30:01", 1), encoding="utf-8")
    elif kind == "missing_row":
        t.write_text("\n".join(ln for ln in txt.splitlines() if not ln.startswith("S-TAX")) + "\n", encoding="utf-8")
    elif kind == "dup_row":
        t.write_text(txt + "S-TAC,имя,ф,п,контроль (не кандидат),%s\n" % H.NOW, encoding="utf-8")
    elif kind == "n_changed":
        _dump_edit(c, lambda k: k[G.KEY].update(n=k[G.KEY]["n"] + 1))
    elif kind == "status":
        t.write_text(txt.replace(G.NOT_RUN, "кандидат на проверку"), encoding="utf-8")
    elif kind == "key_missing":
        _dump_edit(c, lambda k: k.pop(G.KEY))
    else:
        raise AssertionError(kind)


TAMPER = [("syn_later", H.SYN_OK), ("parquet_older", H.SYN_OK), ("eval_older", H.SYN_OK), ("prior_changed", H.SYN_OK), ("spec_changed", H.SYN_OK), ("split_time", H.SYN_OK),
          ("missing_row", H.SYN_OK), ("dup_row", H.SYN_OK), ("n_changed", H.SYN_OK), ("status", H.SYN_NO), ("key_missing", H.SYN_OK)]


@pytest.mark.parametrize("kind,syn", TAMPER)
def test_check_flags_tampering(tmp_path, kind, syn):
    t, c, s, d = H.reg(tmp_path, syn=syn)
    assert G.check(t, d, c, s) == []
    _tamper(kind, t, c, s, d)
    assert G.check(t, d, c, s) != []


def test_check_ignores_foreign_rows_after_ours_by_id_not_position(tmp_path):     # № 164, 174
    t, c, s, d = H.reg(tmp_path)
    with t.open("a", encoding="utf-8") as fh:
        fh.write("Z9,другой лист,ф,п,зарегистрирована,14.11.2026 13:00:00\n")
    assert G.check(t, d, c, s) == []


def test_check_is_read_only_with_outputs_present(tmp_path):     # № 123, TA-M10
    t, c, s, d = H.reg(tmp_path)
    d.mkdir()
    (d / "ta.parquet").write_bytes(b"x")
    before = H.snap(tmp_path)
    G.check(t, d, c, s)
    assert H.snap(tmp_path) == before


def test_cli_check_reads_only_and_exit_codes(tmp_path):     # боевой путь `--check` на копиях через TA_TRIALS / TA_CKPT / TA_DIR
    t, c, s, d = H.reg(tmp_path)
    d.mkdir()
    (d / "ta.parquet").write_bytes(b"x")
    os.utime(d / "ta.parquet", (4102444800, 4102444800))     # mtime после метки регистрации
    before = H.snap(tmp_path)
    r = H.cli(["--check"], t, c, d)
    assert H.snap(tmp_path) == before
    assert r.returncode in (0, 1) and "check" in r.stdout
    assert H.cli(["--bogus"], t, c, d).returncode == 2
