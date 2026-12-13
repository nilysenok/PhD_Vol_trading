"""S-AC-REG, тестировщик: отказы ДО первой записи и мутации AC-M20 (реестр после прогона / без S.AC.SYN, S.AC.OR, TUNE, FREEZE / запись до отказа, № 30, 174), AC-M12 (`--check` пишет, № 123), № 164 (проверка по позиции),
N растёт при непройденном допуске (обе ветки), база N = минимум вместо максимума, префикс реестра не проверяется. Мутант — копия `ac_reg.py` с одной правкой (`H.mutant`); детектор обязан не пустеть на мутанте и быть пустым на коде автора."""
import json
import subprocess
import sys

import pytest

import test_s18_ac_reg_h as H
from test_s18_ac_reg_h import G, untouched  # noqa: F401

CASES = ["no_or", "no_tune", "no_freeze", "no_syn", "syn_not_bool", "n1_not_ok", "parquet_ac.parquet", "parquet_act.parquet", "parquet_acp.parquet", "parquet_aco.parquet", "dup_id", "key_exists", "bad_format", "no_base"]


@pytest.mark.parametrize("case", CASES)
def test_refusal_before_first_write(tmp_path, case):
    assert H.refusal_problems(G, tmp_path, case) == []


def test_or_branch_needs_no_later_keys_and_inputs_dir_files_are_not_outputs(tmp_path):
    t, c, s, d = H.setup(tmp_path, orr=H.OR_NO, tune=None, freeze=None, syn=None)    # AC-DEC-0п: TUNE/FREEZE/SYN не запускались — регистрация проходит
    d.mkdir()
    (d / "feat_ac.parquet").write_bytes(b"x")                                       # вход, не прогноз
    H.call(G, "register", t, c, d, s, now=H.NOW)
    assert H.key(c)["rows"] == 4 and H.key(c)["branch"] == "or"


def test_require_refuses_missing_id(tmp_path):
    t, c, s, d = H.reg(tmp_path)
    for i in H.IDS:
        G.require(i, t)
    with pytest.raises(SystemExit, match="нет в реестре"):
        G.require("S-ACOT", t)


# ---- мутанты: AC-M20 ----
def _caught(tp, case, *pairs) -> list:
    return H.refusal_problems(H.mutant(G, tp, *pairs), tp / "run", case)


MUT_REFUSAL = {
    "parquet_check_removed": ("parquet_ac.parquet", ("    if pq:\n", "    if False:\n")),                       # реестр после прогона (№ 30)
    "or_not_required": ("no_or", ("    if not isinstance(o, dict):\n", "    if False:\n")),
    "tune_not_required": ("no_tune", ("        if not isinstance(cp.get(k), dict):\n", "        if False:\n")),
    "syn_not_required": ("no_syn", ('    if not isinstance(syn, dict) or not isinstance(syn.get("admitted"), bool):\n', "    if False:\n")),
    "n1_not_required": ("n1_not_ok", ('    if syn["admitted"] and cp[TUNE].get("n1_ok") is not True:\n', "    if False:\n")),
    "dup_id_allowed": ("dup_id", ("    if have:\n", "    if False:\n")),
    "key_exists_allowed": ("key_exists", ("    if KEY in cp:\n", "    if False:\n")),
    "format_not_checked": ("bad_format", ("    if _dump(cp) != raw:\n", "    if False:\n")),
    "base_not_required": ("no_base", ("    if not ks:\n", "    if False:\n")),
}


@pytest.mark.parametrize("name", sorted(MUT_REFUSAL))
def test_mutation_refusal_condition_removed_is_caught(tmp_path, name):
    case, pair = MUT_REFUSAL[name]
    assert _caught(tmp_path, case, pair) != []


@pytest.mark.parametrize("case", ["no_syn", "dup_id", "parquet_aco.parquet", "no_base", "no_or"])
def test_mutation_write_before_refusal_is_caught(tmp_path, case):                  # запись до отказа (№ 174): мутант пишет строку в реестр до проверок
    pair = ("    pq = _parquet(ac_dir)\n", '    pq = _parquet(ac_dir)\n    trials.open("a", encoding="utf-8").write("# до отказа\\n")\n')
    assert any("до отказа" in b for b in _caught(tmp_path, case, pair))


def test_mutation_write_after_branch_before_base_is_caught(tmp_path):              # запись между branch и base_n (отказ no_base после записи)
    pair = ("    nb, wb = base_n(cp)     # отказ здесь — до любой записи\n", '    trials.open("a", encoding="utf-8").write("# до отказа\\n")\n    nb, wb = base_n(cp)\n')
    assert any("до отказа" in b for b in _caught(tmp_path, "no_base", pair))


# ---- N не растёт при непройденном допуске / предпроверке; база = максимум ----
@pytest.mark.parametrize("br,kw", [("syn", dict(syn=H.SYN_NO)), ("or", dict(orr=H.OR_NO, tune=None, freeze=None, syn=None))])
def test_mutation_n_grows_at_failed_branch_is_caught(tmp_path, br, kw):
    m = H.mutant(G, tmp_path, ('    add, addw = (ADD, ADD_WIDE) if br == "ok" else (0, 0)\n    now, prior', "    add, addw = ADD, ADD_WIDE\n    now, prior"))
    t, c, s, d = H.setup(tmp_path / "w", **kw)
    H.call(m, "register", t, c, d, s, now=H.NOW)
    assert H.key(c)["n"] == 881 and H.chk(G, t, c, d, s) != []


def test_mutation_n_not_grown_at_ok_is_caught(tmp_path):                           # зеркально: допуск пройден, N не вырос
    m = H.mutant(G, tmp_path, ('    add, addw = (ADD, ADD_WIDE) if br == "ok" else (0, 0)\n    now, prior', "    add, addw = 0, 0\n    now, prior"))
    t, c, s, d = H.setup(tmp_path / "w")
    H.call(m, "register", t, c, d, s, now=H.NOW)
    assert H.key(c)["n"] == 877 and H.chk(G, t, c, d, s) != []


def test_mutation_five_rows_acot_registered_is_caught(tmp_path):                   # AC-M22: S-ACOT зарегистрирован пятой строкой (по образцу AL) — по id проверка не видит лишнего → ловит число rows
    t, c, s, d = H.reg(tmp_path / "w")
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.KEY]["rows"] = 5
    H.dump(c, k)
    assert H.chk(G, t, c, d, s) != []


def test_mutation_base_n_min_instead_of_max_is_caught(tmp_path):
    m = H.mutant(G, tmp_path, ('return max(k["n"] for k in ks), max(k["n_wide"] for k in ks)', 'return min(k["n"] for k in ks), min(k["n_wide"] for k in ks)'))
    t, c, s, d = H.setup(tmp_path / "w")
    H.call(m, "register", t, c, d, s, now=H.NOW)
    assert H.key(c)["n_base"] == 873 != 877


def test_mutation_base_n_includes_own_key_is_caught(tmp_path):
    m = H.mutant(G, tmp_path, ('n.endswith(".registered") and n != KEY and', 'n.endswith(".registered") and'))
    cp = {"S.TA.registered": dict(n=877, n_wide=3459), G.KEY: dict(n=881, n_wide=3467)}
    assert G.base_n(cp) == (877, 3459) and m.base_n(cp) == (881, 3467)


def test_mutation_check_by_position_is_caught(tmp_path):                           # № 164
    m = H.mutant(G, tmp_path, ('    rows = cur[cur["id"].isin(IDS)]\n    bad = []', '    rows = cur.tail(4)\n    bad = []'))
    t, c, s, d = H.reg(tmp_path / "w")
    t.write_text(t.read_text(encoding="utf-8") + "Z9,чужая,ф,п,с,14.11.2026 15:00:00\n", encoding="utf-8")
    assert not any("строк" in b for b in H.chk(G, t, c, d, s))
    assert any("строк" in b for b in H.chk(m, t, c, d, s))


def test_mutation_prior_prefix_not_checked_is_caught(tmp_path):
    m = H.mutant(G, tmp_path, ('    if "prior_bytes" in k and ', "    if False and "))
    t, c, s, d = H.reg(tmp_path / "w")
    t.write_bytes(t.read_bytes().replace("имя".encode(), "ИМЯ".encode(), 1))
    assert any("прежняя часть" in b for b in H.chk(G, t, c, d, s)) and not any("прежняя часть" in b for b in H.chk(m, t, c, d, s))


def test_mutation_status_not_compared_is_caught(tmp_path):
    m = H.mutant(G, tmp_path, ("    if any(want.get(i) != s for i, s in zip(rows[\"id\"], rows[\"status\"])):\n", "    if False:\n"))
    t, c, s, d = H.reg(tmp_path / "w", syn=H.SYN_NO)
    k = json.loads(c.read_text(encoding="utf-8"))
    k[G.SYN]["admitted"] = False
    t.write_text(t.read_text(encoding="utf-8").replace(H.NOT_RUN["syn"], '"кандидат на проверку; ' + H.NOTE + '"'), encoding="utf-8")
    assert any("статус" in b for b in H.chk(G, t, c, d, s)) and not any("статус" in b for b in H.chk(m, t, c, d, s))


# ---- AC-M12: `--check` пишет ----
def _run_script(path, t, c, d):
    env = dict(H.os.environ, AC_TRIALS=str(t), AC_CKPT=str(c), AC_DIR=str(d), PYTHONPATH=str(G.ROOT))
    return subprocess.run([sys.executable, "-W", "ignore", str(path), "--check"], cwd=str(G.ROOT), env=env, capture_output=True, text=True)


def test_check_cli_honest_ok_and_mutation_that_writes_is_caught(tmp_path):
    t, c, s, d = H.reg(tmp_path / "w", syn=H.SYN_NO)
    honest = tmp_path / "honest.py"
    src = H.Path(G.__file__).read_text(encoding="utf-8")
    assert src.count("SPEC = ROOT") == 1 and src.count("        b = check()\n") == 1
    honest.write_text(src.replace("SPEC = ROOT", "SPEC = Path(r'%s')  # " % s, 1), encoding="utf-8")
    p = _run_script(honest, t, c, d)
    assert p.returncode == 0 and "check ok" in p.stdout, p.stdout
    mut = tmp_path / "mut_writes.py"
    mut.write_text(src.replace("SPEC = ROOT", "SPEC = Path(r'%s')  # " % s, 1).replace("        b = check()\n", '        b = check()\n        TRIALS.open("a", encoding="utf-8").write("# пишет\\n")\n'), encoding="utf-8")
    snap = H.snap(tmp_path / "w")
    q = _run_script(mut, t, c, d)
    assert q.returncode == 1 and "AC-M12" in q.stdout
    t.write_bytes(t.read_bytes().replace("# пишет\n".encode(), b""))               # откат правки мутанта в копии
    assert H.snap(tmp_path / "w") == snap
    assert json.loads(c.read_text(encoding="utf-8"))[G.KEY]["rows"] == 4
