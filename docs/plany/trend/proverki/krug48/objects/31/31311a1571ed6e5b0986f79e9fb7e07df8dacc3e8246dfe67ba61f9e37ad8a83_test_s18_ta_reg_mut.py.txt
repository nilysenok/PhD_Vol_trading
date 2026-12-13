"""S-TA-REG, тестировщик: мутации регистратора (TA-M13 «реестр после прогноза» и «без S.TA.SYN», запись до отказа — № 174; проверка по позиции — № 164; N своего ключа — № 178; одна метка; слияние ключа — № 145).
Мутант = копия `ta_reg.py` с одной правкой (`H.mutant`). Детектор на честном модуле обязан быть пустым, на мутанте — непустым. Всё через tmp."""
import json
import os
import subprocess
import sys

import pytest

import test_s18_ta_reg_h as H
from test_s18_ta_reg_h import G, untouched  # noqa: F401
from test_s18_ta_reg import _tamper

ALL = ("ta", "tac", "tax", "tap")


def output_problems(m, tp, syn=H.SYN_OK, head=H.HEAD, want=(877, 3459)):
    """Всё, что обязана оставить регистрация: 4 строки одной меткой, статус по допуску, ключ, чужие ключи и прежняя часть побайтно (№ 145)."""
    t, c, s, d = H.setup(tp, syn=syn, head=head)
    k0 = json.loads(c.read_text(encoding="utf-8"))
    m.register(now=H.NOW, trials=t, ta_dir=d, ckpt=c, spec=s)
    bad = ["check: %s" % b for b in G.check(t, d, c, s)]
    k = json.loads(c.read_text(encoding="utf-8"))
    kk = k.get(G.KEY, {})
    if any(k.get(n) != v for n, v in k0.items()):
        bad.append("чужие ключи CHECKPOINT изменены или потеряны")
    adm = syn is H.SYN_OK
    if (kk.get("n"), kk.get("n_wide")) != (want if adm else (873, 3451)) or kk.get("syn") is not adm or kk.get("spec_sha256") != H.sha(s):
        bad.append("ключ: %s" % kk)
    rows = t.read_text(encoding="utf-8").splitlines()[-4:]
    if not t.read_bytes().startswith(head.encode()) or [r.split(",")[0] for r in rows] != list(H.IDS) or sum(H.NOW in r for r in rows) != 4:
        bad.append("строки реестра: %s" % rows)
    if any(("не запускалось" in r) is adm for r in rows):
        bad.append("статус строк не по допуску")
    return bad


def check_problems(m, tp, kind, syn=H.SYN_OK):
    t, c, s, d = H.reg(tp, syn=syn)
    if kind == "foreign_tail_ok":     # честная проверка не должна ложно тревожиться из-за чужой строки после наших (№ 164)
        with t.open("a", encoding="utf-8") as fh:
            fh.write("Z9,другой лист,ф,п,зарегистрирована,14.11.2026 13:00:00\n")
        got = m.check(t, d, c, s)
        return ["ложная тревога: %s" % got] * bool(got)
    _tamper(kind, t, c, s, d)
    return [] if m.check(t, d, c, s) else ["проверка не заметила: %s" % kind]


def wrap_write_first(m, tp, case):
    """Мутант-обёртка: запись в реестр ДО отказа (№ 174)."""
    def register(**kw):
        with kw["trials"].open("a", encoding="utf-8") as fh:
            fh.write("S-TA,x,y,z,w,%s\n" % kw["now"])
        return G.register(**kw)
    return H.refusal_problems(type("M", (), {"register": staticmethod(register)}), tp, case)


OUTS_LINE = 'OUTS = ("ta.parquet", "tac.parquet", "tax.parquet", "tap.parquet")'
REFUSE = {     # имя мутанта → (случай-детектор, правка)
    "any_parquet": ("parquet_ta.parquet", ("if pq:", "if False:")), "dup_id": ("dup_id", ("if have:", "if False:")), "key_exists": ("key_exists", ("if KEY in cp:", "if False:")),
    "no_syn": ("no_syn", ("if adm is None:", "if False:")), "bad_format": ("bad_format", ("if _dump(cp) != raw:", "if False:")),
}
for _n in ALL:     # TA-M13: сторож смотрит не на все четыре выхода
    _rest = ", ".join('"%s.parquet"' % x for x in ALL if x != _n)
    REFUSE["outs_without_" + _n] = ("parquet_%s.parquet" % _n, (OUTS_LINE, "OUTS = (%s)" % _rest))
LATE = ("nb, wb = base_n(cp)     # отказ здесь — до любой записи", "nb, wb = 0, 0")
LATE2 = ('    cp = json.loads(ckpt.read_text(encoding="utf-8"))     # слияние по свежему содержимому', '    cp = json.loads(ckpt.read_text(encoding="utf-8"))\n    nb, wb = base_n(cp)')


@pytest.mark.parametrize("name", sorted(REFUSE))
def test_mut_m13_refusal_condition_removed_is_caught(tmp_path, name):
    case, pair = REFUSE[name]
    assert H.refusal_problems(G, tmp_path / "ok", case) == []
    m = H.mutant(G, tmp_path / "m", pair)
    assert H.refusal_problems(m, tmp_path / "bad", case) != []


@pytest.mark.parametrize("case", ["parquet_ta.parquet", "dup_id", "no_syn", "key_exists"])
def test_mut_m13_row_written_before_refusal_is_caught(tmp_path, case):
    assert wrap_write_first(G, tmp_path / "w", case) != []     # детектор непуст, когда запись идёт до отказа (№ 30, 174)


def test_mut_class_174_base_n_after_write_is_caught(tmp_path):     # отказ «нет S.*.registered» уже после дописи реестра
    assert H.refusal_problems(G, tmp_path / "ok", "no_base") == []
    m = H.mutant(G, tmp_path / "m", LATE, LATE2)
    assert H.refusal_problems(m, tmp_path / "bad", "no_base") != []


def test_mut_parquet_glob_blocks_input_files_is_caught(tmp_path):     # входные parquet каталога — не прогноз, регистрация допустима
    def det(m, tp):
        t, c, s, d = H.setup(tp)
        d.mkdir()
        for n in ("inputs.parquet", "feat_ta.parquet"):
            (d / n).write_bytes(b"x")
        try:
            m.register(now=H.NOW, trials=t, ta_dir=d, ckpt=c, spec=s)
        except SystemExit as e:
            return [str(e)]
        return []
    assert det(G, tmp_path / "ok") == []
    m = H.mutant(G, tmp_path / "m", ('return [n for n in OUTS if (ta_dir / n).exists()]', 'return sorted(p.name for p in ta_dir.glob("*.parquet"))'))
    assert det(m, tmp_path / "bad") != []


REG_MUT = {
    "n_grows_when_not_admitted": ([("add, addw = (ADD, ADD_WIDE) if adm else (0, 0)", "add, addw = (ADD, ADD_WIDE)")], H.SYN_NO),
    "n_not_grows_when_admitted": ([("add, addw = (ADD, ADD_WIDE) if adm else (0, 0)", "add, addw = (0, 0)")], H.SYN_OK),
    "add_1": ([('"S.TA.SYN", 4, 8', '"S.TA.SYN", 1, 8')], H.SYN_OK),
    "add_wide_5": ([('"S.TA.SYN", 4, 8', '"S.TA.SYN", 4, 5')], H.SYN_OK),
    "base_min_instead_of_max": ([('return max(k["n"] for k in ks), max(k["n_wide"] for k in ks)', 'return min(k["n"] for k in ks), min(k["n_wide"] for k in ks)')], H.SYN_OK),
    "status_ignores_admission": ([("for r in (ROWS if adm else ROWS_NO)])[COLS]", "for r in ROWS])[COLS]")], H.SYN_NO),
    "rows_not_one_label": ([("(*r, now)))", '(*r, now if r[0] != "S-TAP" else now[:-1] + "1")))')], H.SYN_OK),
    "other_keys_lost": ([('    cp = json.loads(ckpt.read_text(encoding="utf-8"))     # слияние по свежему содержимому', "    cp = {}")], H.SYN_OK),
    "syn_flag_always_true": ([("rows=len(ROWS), syn=adm,", "rows=len(ROWS), syn=True,")], H.SYN_NO),
    "spec_sha_stub": ([("spec_sha256=_sha(spec)", 'spec_sha256="0" * 64')], H.SYN_OK),
}


@pytest.mark.parametrize("name", sorted(REG_MUT))
def test_mut_register_output_is_caught(tmp_path, name):
    pairs, syn = REG_MUT[name]
    assert output_problems(G, tmp_path / "ok", syn) == []
    m = H.mutant(G, tmp_path / "m", *pairs)
    assert output_problems(m, tmp_path / "bad", syn) != []


def test_mut_base_includes_own_key_is_caught_when_own_key_is_larger(tmp_path):     # № 178: свой ключ больше базы — max по всем даёт чужой N
    k = {"S.AM.registered": dict(n=873, n_wide=3451), G.KEY: dict(n=9999, n_wide=99999)}
    assert G.base_n(k) == (873, 3451)
    m = H.mutant(G, tmp_path / "m", ("and n != KEY ", ""))
    assert m.base_n(k) != (873, 3451)


def test_mut_no_newline_before_rows_is_caught(tmp_path):
    head = H.HEAD.rstrip("\n")
    assert output_problems(G, tmp_path / "ok", head=head) == []
    m = H.mutant(G, tmp_path / "m", ('("" if prior.endswith(b"\\n") else "\\n")', '""'))
    assert output_problems(m, tmp_path / "bad", head=head) != []


CHK = {
    "syn_later": ('_t(reg[0]) > st', 'True', H.SYN_OK), "parquet_older": ('_t(reg[0]) < first', 'True', H.SYN_OK), "eval_older": ('_t(reg[0]) < kt', 'True', H.SYN_OK),
    "prior_changed": ('if "prior_bytes" in k and hashlib', 'if False and hashlib', H.SYN_OK), "spec_changed": ('if k.get("spec_sha256") != _sha(spec):', 'if False:', H.SYN_OK),
    "status": ('if any(want.get(i) != s for i, s in zip(rows["id"], rows["status"])):', 'if False:', H.SYN_NO),
    "missing_row": ('if len(rows) != len(IDS) or set(rows["id"]) != set(IDS) or rows["id"].duplicated().any():', 'if False:', H.SYN_OK),
    "dup_row": ('if len(rows) != len(IDS) or set(rows["id"]) != set(IDS) or rows["id"].duplicated().any():', 'if False:', H.SYN_OK),
    "n_changed": ('k.get("n") == k["n_base"] + (ADD if adm else 0) and ', '', H.SYN_OK),
    "foreign_tail_ok": ('rows = cur[cur["id"].isin(IDS)]', 'rows = cur.tail(4)', H.SYN_OK),     # № 164, 174: по позиции вместо id
}


@pytest.mark.parametrize("name", sorted(CHK))
def test_mut_check_is_caught(tmp_path, name):
    old, new, syn = CHK[name]
    assert check_problems(G, tmp_path / "ok", name, syn) == []
    m = H.mutant(G, tmp_path / "m", (old, new))
    assert check_problems(m, tmp_path / "bad", name, syn) != []


def test_mut_check_split_label_is_caught(tmp_path):     # метка registered_at не одна: нужно снять обе проверки, чтобы не заметить
    assert check_problems(G, tmp_path / "ok", "split_time") == []
    m = H.mutant(G, tmp_path / "m", ("if len(reg) != 1:", "if False:"), ('[k.get("registered_at")] == reg and ', ""))
    assert check_problems(m, tmp_path / "bad", "split_time") != []


CHECK_HEAD = "def check(trials: Path = TRIALS, ta_dir: Path = TA_DIR, ckpt: Path = CKPT, spec: Path = SPEC) -> list:\n    cur = _read(trials)"
WRITING = CHECK_HEAD + '\n    with trials.open("a", encoding="utf-8") as fh:\n        fh.write("Z9,x,y,z,w,14.11.2026 14:00:00\\n")'


def test_mut_m10_check_that_writes_is_caught_by_library_snapshot(tmp_path):     # TA-M10: `check` дописывает реестр — снимок до/после это видит
    t, c, s, d = H.reg(tmp_path / "ok")
    before = H.snap(tmp_path / "ok")
    G.check(t, d, c, s)
    assert H.snap(tmp_path / "ok") == before
    m = H.mutant(G, tmp_path / "m", (CHECK_HEAD, WRITING))
    t2, c2, s2, d2 = H.reg(tmp_path / "bad")
    before = H.snap(tmp_path / "bad")
    m.check(t2, d2, c2, s2)
    assert H.snap(tmp_path / "bad") != before


def test_mut_m10_cli_check_that_writes_stops_with_own_guard(tmp_path):     # боевой путь: сторож `--check` внутри самого модуля ловит пишущую проверку
    t, c, s, d = H.reg(tmp_path / "w")
    src = (G.ROOT / "models_v2/s18/ta_reg.py").read_text(encoding="utf-8")
    assert src.count(CHECK_HEAD) == 1
    script = tmp_path / "ta_reg_mut.py"
    script.write_text(src.replace(CHECK_HEAD, WRITING), encoding="utf-8")
    env = dict(os.environ, TA_TRIALS=str(t), TA_CKPT=str(c), TA_DIR=str(d), PYTHONPATH=str(G.ROOT))
    r = subprocess.run([sys.executable, "-W", "ignore", str(script), "--check"], cwd=str(G.ROOT), env=env, capture_output=True, text=True)
    assert r.returncode == 1 and "TA-M10" in r.stdout
    h = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.ta_reg", "--check"], cwd=str(G.ROOT), env=dict(env, TA_TRIALS=str(tmp_path / "w" / "ALL_TRIALS.csv")), capture_output=True, text=True)
    assert "TA-M10" not in h.stdout
