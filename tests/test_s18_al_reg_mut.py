"""S-AL-REG, тестировщик: отказы ДО первой записи и мутации AL-M13 (реестр после прогона / без S.AL.SYN, S.AL.TUNE / запись до отказа, № 30, 174), AL-M9 (`--check` пишет, № 123), № 164 (проверка по позиции),
N растёт при непройденном допуске, база N = минимум вместо максимума, префикс реестра не проверяется. Мутант — копия `al_reg.py` с одной правкой (`H.mutant`); детектор обязан не пустеть на мутанте и быть пустым на коде автора."""
import json
import subprocess
import sys

import pytest

import test_s18_al_reg_h as H
from test_s18_al_reg_h import G, untouched  # noqa: F401

CASES = ["no_syn", "no_tune", "parquet_al.parquet", "parquet_alt.parquet", "parquet_alp.parquet", "parquet_alo.parquet", "parquet_alot.parquet", "dup_id", "key_exists", "bad_format", "no_base"]


@pytest.mark.parametrize("case", CASES)
def test_refusal_before_first_write(tmp_path, case):
    assert H.refusal_problems(G, tmp_path, case) == []


def test_inputs_of_forecast_dir_are_not_outputs(tmp_path):                         # act/feat — входы, не прогноз (№ 30 не должен блокировать их)
    t, c, s, d = H.setup(tmp_path)
    d.mkdir()
    (d / "feat_al.parquet").write_bytes(b"x")
    H.call(G, "register", t, c, d, s, now=H.NOW)
    assert H.key(c)["rows"] == 5


def test_require_refuses_missing_id(tmp_path):
    t, c, s, d = H.reg(tmp_path)
    for i in H.IDS:
        G.require(i, t)
    with pytest.raises(SystemExit, match="нет в реестре"):
        G.require("S-ALX", t)


# ---- мутанты: AL-M13 ----
def _caught(tp, case, *pairs) -> list:
    return H.refusal_problems(H.mutant(G, tp, *pairs), tp / "run", case)


MUT_REFUSAL = {
    "parquet_check_removed": ("parquet_al.parquet", ("    if pq:\n", "    if False:\n")),                       # реестр после прогона (№ 30)
    "syn_not_required": ("no_syn", ('    if not isinstance(syn, dict) or not isinstance(syn.get("admitted"), bool):\n', "    if False:\n")),
    "tune_not_required": ("no_tune", ("    if not isinstance(tune, dict):\n", "    if False:\n")),
    "dup_id_allowed": ("dup_id", ("    if have:\n", "    if False:\n")),
    "key_exists_allowed": ("key_exists", ("    if KEY in cp:\n", "    if False:\n")),
    "format_not_checked": ("bad_format", ("    if _dump(cp) != raw:\n", "    if False:\n")),
    "base_not_required": ("no_base", ("    if not ks:\n", "    if False:\n")),
}


@pytest.mark.parametrize("name", sorted(MUT_REFUSAL))
def test_mutation_refusal_condition_removed_is_caught(tmp_path, name):
    case, pair = MUT_REFUSAL[name]
    assert _caught(tmp_path, case, pair) != []


@pytest.mark.parametrize("case", ["no_syn", "dup_id", "parquet_alot.parquet", "no_base"])
def test_mutation_write_before_refusal_is_caught(tmp_path, case):                  # запись до отказа (№ 174): мутант пишет строку в реестр до проверок
    pair = ("    pq = _parquet(al_dir)\n", '    pq = _parquet(al_dir)\n    trials.open("a", encoding="utf-8").write("# до отказа\\n")\n')
    assert any("до отказа" in b for b in _caught(tmp_path, case, pair))


# ---- N не растёт при непройденном допуске; база = максимум ----
def test_mutation_n_grows_at_failed_syn_is_caught(tmp_path):
    m = H.mutant(G, tmp_path, ('    add, addw = (ADD, ADD_WIDE) if br == "ok" else (0, 0)\n    now, prior', "    add, addw = ADD, ADD_WIDE\n    now, prior"))
    t, c, s, d = H.setup(tmp_path / "w", syn=H.SYN_NO)
    H.call(m, "register", t, c, d, s, now=H.NOW)
    assert H.key(c)["n"] == 882 and H.chk(G, t, c, d, s) != []                     # честный check видит рост N при непройденном допуске


def test_mutation_base_n_min_instead_of_max_is_caught(tmp_path):
    m = H.mutant(G, tmp_path, ('return max(k["n"] for k in ks), max(k["n_wide"] for k in ks)', 'return min(k["n"] for k in ks), min(k["n_wide"] for k in ks)'))
    t, c, s, d = H.setup(tmp_path / "w")
    H.call(m, "register", t, c, d, s, now=H.NOW)
    assert H.key(c)["n_base"] == 873 != 877                                         # база обязана быть S.TA (877), а не минимум


def test_mutation_check_by_position_is_caught(tmp_path):                           # № 164
    m = H.mutant(G, tmp_path, ('    rows = cur[cur["id"].isin(IDS)]\n    bad = []', '    rows = cur.tail(5)\n    bad = []'))
    t, c, s, d = H.reg(tmp_path / "w")
    t.write_text(t.read_text(encoding="utf-8") + "Z9,чужая,ф,п,с,14.11.2026 15:00:00\n", encoding="utf-8")
    assert not any("строк" in b for b in H.chk(G, t, c, d, s))
    assert any("строк" in b for b in H.chk(m, t, c, d, s))


def test_mutation_prior_prefix_not_checked_is_caught(tmp_path):
    m = H.mutant(G, tmp_path, ('    if "prior_bytes" in k and ', "    if False and "))
    t, c, s, d = H.reg(tmp_path / "w")
    t.write_bytes(t.read_bytes().replace("имя".encode(), "ИМЯ".encode(), 1))
    assert any("прежняя часть" in b for b in H.chk(G, t, c, d, s)) and not any("прежняя часть" in b for b in H.chk(m, t, c, d, s))


# ---- AL-M9: `--check` пишет ----
def _run_script(path, t, c, d):
    env = dict(H.os.environ, AL_TRIALS=str(t), AL_CKPT=str(c), AL_DIR=str(d), PYTHONPATH=str(G.ROOT))
    return subprocess.run([sys.executable, "-W", "ignore", str(path), "--check"], cwd=str(G.ROOT), env=env, capture_output=True, text=True)


def test_check_cli_honest_ok_and_mutation_that_writes_is_caught(tmp_path):
    t, c, s, d = H.reg(tmp_path / "w", syn=H.SYN_NO)
    honest = tmp_path / "honest.py"
    honest.write_text(H.Path(G.__file__).read_text(encoding="utf-8").replace("SPEC = ROOT", "SPEC = Path(r'%s')  # " % s, 1), encoding="utf-8")
    p = _run_script(honest, t, c, d)
    assert p.returncode == 0 and "check ok" in p.stdout, p.stdout
    src = H.Path(G.__file__).read_text(encoding="utf-8")
    assert src.count("        b = check()\n") == 1
    mut = tmp_path / "mut_writes.py"
    mut.write_text(src.replace("SPEC = ROOT", "SPEC = Path(r'%s')  # " % s, 1).replace("        b = check()\n", '        b = check()\n        TRIALS.open("a", encoding="utf-8").write("# пишет\\n")\n'), encoding="utf-8")
    snap = H.snap(tmp_path / "w")
    q = _run_script(mut, t, c, d)
    assert q.returncode == 1 and "AL-M9" in q.stdout
    t.write_bytes(t.read_bytes().replace("# пишет\n".encode(), b""))               # откат правки мутанта в копии
    assert H.snap(tmp_path / "w") == snap
    assert json.loads(c.read_text(encoding="utf-8"))[G.KEY]["rows"] == 5
