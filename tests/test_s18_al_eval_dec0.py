"""S-AL-EVAL, тестировщик: AL-DEC-0д (допуск AL-SYN не пройден, исход 14.11) и AL-DEC-0н (Н.1/Н.2 не выполнены) — S_AL_SPEC разд. 6.6, 8; гейты E.G1–E.G2 для исходов без реальных рядов.
Фикстура — копия CHECKPOINT в tmp (ключи S.AL.TUNE, S.AL.SYN, S.AL.registered в форме боевых), в rep — подставные S_AL_TUNE.csv и S_AL_SYN.csv с sha из ключей; боевые файлы не читаются и не пишутся.
Две строки DEC: «AL-DEC» (значение AL-DEC-0д, числа допуска из ключа) и «ответ Ж-270» = «не проверено» (никогда «да»). Мутанты — копии `al_eval.py` (`H.mutant`): ответ «да»; числа не из ключа; код 0н вместо 0д;
ключ после таблицы; таблица не сверяется; `--check` пишет (AL-M9); допущенный исход (N вырос) не отвергается."""
import hashlib
import json
import pathlib
import subprocess
import sys

import pandas as pd
import pytest

import test_s18_al_reg_h as H
from models_v2.s18 import al_eval as E
from test_s18_al_reg_h import untouched  # noqa: F401

SYN = dict(admitted=False, written_at="14.11.2026 13:13:21", thresholds=dict(share_min=0.1, null_min_pct=-0.15),
           a=dict(passed=True, **{"Y.mem.new.share_e.mean": 0.2987, "Y.mem.new.share_e.lo": 0.2011, "Y.mem.new.share_e.hi": 0.3712, "Y.mem.new.d_AM_AMP_e.mean": -0.00091, "Y.mem.new.d_AM_AMP_e.hi": -0.00082}),
           a1=dict(passed=False, **{"Y.int.new.share_e.mean": 0.0344, "Y.int.new.share_e.lo": -0.0265, "Y.int.new.share_e.hi": 0.0874}),
           v=dict(passed=True, **{"Y.null.dq_new_AM_ALT_pct": -0.0302, "Y.null.dq_new_AMP_ALT_pct": 0.0140}))
TUNE = dict(R=64, n1_ok=True, n1_months=7200, n1_ties=4415, n1_changed=3980, n2=dict(passed=True, d_bar=0.1437, lo=0.0760, hi=0.2115, sd=0.15))
REGK = dict(n=877, n_base=877, n_wide=3459, n_wide_base=3459, rows=5, syn=False, tune=True, registered_at="14.11.2026 13:20:00")


def f(x, fm="%.4f"):
    return (fm % x).replace(".", ",").replace("-", "−")


def build(tp, syn=SYN, tune=TUNE, regk=REGK):
    tp.mkdir(parents=True, exist_ok=True)
    rep, ck = tp / "rep", tp / "CHECKPOINT.json"
    rep.mkdir()
    for n in ("S_AL_TUNE.csv", "S_AL_SYN.csv"):
        (rep / n).write_text("k,v\n" + n + ",1\n", encoding="utf-8")
    sh = lambda n: hashlib.sha256((rep / n).read_bytes()).hexdigest()
    cp = {"S.AL.TUNE": dict(tune, csv_sha256=sh("S_AL_TUNE.csv")), "S.AL.SYN": dict(syn, csv_sha256=sh("S_AL_SYN.csv")), "S.AL.registered": dict(regk), "S.TA.registered": dict(n=877, n_wide=3459), "x": 1}
    H.dump(ck, cp)
    return rep, ck


def snap(rep, ck):
    return {str(p): H.sha(p) for p in (*sorted(rep.glob("*")), ck)}


def dec(rep):
    return pd.read_csv(rep / "S_AL_DEC.csv", comment="#").set_index("id")


def problems(mod, tp) -> list:
    """Детектор исхода 0д: честная запись и две строки DEC; пустой список — честный код."""
    rep, ck = build(tp)
    order = []
    orig = pathlib.Path.write_text

    def spy(self, *a, **k):
        if self.name == E.DEC:
            order.append(mod.KEY in json.loads(ck.read_text(encoding="utf-8")))
        return orig(self, *a, **k)
    pathlib.Path.write_text = spy
    try:
        mod.write_dec0(rep, ck)
    finally:
        pathlib.Path.write_text = orig
    d, bad = dec(rep), []
    bad += ["ключ S.AL.eval не записан раньше таблицы"] * (order != [True])
    t = d.at["AL-DEC", "text"] if list(d.index) == ["AL-DEC", "ответ Ж-270"] else ""
    bad += ["строки DEC: %s" % list(d.index)] * (not t)
    bad += ["код %s ≠ AL-DEC-0д" % d.at["AL-DEC", "value"]] * (t != "" and d.at["AL-DEC", "value"] != "AL-DEC-0д")
    want = [f(0.2987, "%.3f"), f(0.2011, "%.3f"), f(0.3712, "%.3f"), f(-0.00091, "%.5f"), f(-0.00082, "%.5f"), f(0.0344, "%.3f"), "−0,030", "+0,014", f(0.1, "%g"), f(-0.15, "%g")]
    bad += ["число не из ключа: %s" % w for w in want if t and w not in t]
    bad += ["ответ ≠ «не проверено»: %r" % d.at["ответ Ж-270", "value"]] * (t != "" and d.at["ответ Ж-270", "value"] != "не проверено")
    k = json.loads(ck.read_text(encoding="utf-8"))[mod.KEY]
    bad += ["ключ: decision/answer/n"] * ((k["decision"], k["answer"], k["n"], k["n_wide"]) != ("AL-DEC-0д", "не проверено", 877, 3459))
    return bad


def test_dec0d_honest_two_rows_numbers_from_key_answer_not_checked(tmp_path):
    assert problems(E, tmp_path) == []
    rep = tmp_path / "rep"
    t = dec(rep).at["AL-DEC", "text"]
    assert t.startswith("допуск AL-SYN не пройден (части:") and t.endswith("пилот не запускался") and "да" != dec(rep).at["ответ Ж-270", "value"]
    assert sorted(p.name for p in rep.iterdir()) == ["S_AL_DEC.csv", "S_AL_SYN.csv", "S_AL_TUNE.csv"] and E.check(rep, tmp_path / "CHECKPOINT.json") == []


def test_other_key_other_numbers_other_text(tmp_path):                              # числа берутся из ключа, а не зашиты
    rep, ck = build(tmp_path, syn=dict(SYN, a=dict(SYN["a"], **{"Y.mem.new.share_e.mean": 0.0712})))
    E.write_dec0(rep, ck)
    t = dec(rep).at["AL-DEC", "text"]
    assert "0,071" in t and "0,299" not in t


def test_dec0n_when_tune_fails_syn_not_required(tmp_path):
    rep, ck = build(tmp_path, tune=dict(TUNE, n2=dict(TUNE["n2"], passed=False)), regk=dict(REGK, tune=False))
    cp = json.loads(ck.read_text(encoding="utf-8"))
    del cp["S.AL.SYN"]
    H.dump(ck, cp)
    E.write_dec0(rep, ck)
    d = dec(rep)
    assert d.at["AL-DEC", "value"] == "AL-DEC-0н" and d.at["AL-DEC", "text"].startswith("новая процедура не сделала задуманного на настроечном наборе (Н.1 (технический) пройдена")
    assert f(0.1437) in d.at["AL-DEC", "text"] and f(0.0760) in d.at["AL-DEC", "text"] and d.at["ответ Ж-270", "value"] == "не проверено"


@pytest.mark.parametrize("case", ["key_exists", "admitted", "n_grew", "bad_format", "no_registration"])
def test_write_refused_before_any_write(tmp_path, case):
    kw = dict(admitted=dict(syn=dict(SYN, admitted=True), regk=dict(REGK, syn=True)), n_grew=dict(regk=dict(REGK, n=882, n_wide=3469))).get(case, {})
    rep, ck = build(tmp_path, **kw)
    cp = json.loads(ck.read_text(encoding="utf-8"))
    if case == "key_exists":
        cp["S.AL.eval"] = dict(x=1)
        H.dump(ck, cp)
    if case == "bad_format":
        ck.write_text(json.dumps(cp), encoding="utf-8")
    if case == "no_registration":
        del cp["S.AL.registered"]
        H.dump(ck, cp)
    before = snap(rep, ck)
    with pytest.raises(SystemExit):
        E.write_dec0(rep, ck)
    assert snap(rep, ck) == before and not (rep / "S_AL_DEC.csv").exists()


def test_check_catches_substituted_code_number_answer_and_key(tmp_path):
    rep, ck = build(tmp_path)
    E.write_dec0(rep, ck)
    ok = (rep / "S_AL_DEC.csv").read_text(encoding="utf-8")
    for old, new in (("AL-DEC-0д", "AL-DEC-1"), ("0,299", "0,399"), ("не проверено,", "да,")):
        assert old in ok, old
        (rep / "S_AL_DEC.csv").write_text(ok.replace(old, new, 1), encoding="utf-8")
        assert E.check(rep, ck) != [], old
    (rep / "S_AL_DEC.csv").write_text(ok, encoding="utf-8")
    cp = json.loads(ck.read_text(encoding="utf-8"))
    cp["S.AL.eval"]["n"] = 882
    H.dump(ck, cp)
    assert any("N в ключе" in b for b in E.check(rep, ck))
    cp["S.AL.eval"]["n"] = 877
    H.dump(ck, cp)
    (rep / "S_AL_SYN.csv").write_text("подмена", encoding="utf-8")                  # sha исходного CSV допуска ≠ ключу
    assert any("S_AL_SYN.csv" in b for b in E.check(rep, ck))


def test_check_reads_only_python_and_cli(tmp_path):
    rep, ck = build(tmp_path)
    E.write_dec0(rep, ck)
    before = snap(rep, ck)
    assert E.check(rep, ck) == [] and snap(rep, ck) == before
    env = dict(H.os.environ, AL_REP=str(rep), AL_CKPT=str(ck), PYTHONPATH=str(E.ROOT))
    p = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.al_eval", "--check"], cwd=str(E.ROOT), env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "S-AL eval --check: ok" in p.stdout and "AL-DEC-0д" in p.stdout and snap(rep, ck) == before


# ---- мутанты ----
MUT = {
    "answer_yes": [('dict(id="ответ Ж-270", condition=QUESTION, value="не проверено"', 'dict(id="ответ Ж-270", condition=QUESTION, value="да"')],
    "numbers_not_from_key": [('num(a["Y.mem.new.share_e.mean"], "%.3f")', '"0,150"')],        # значение, не равное числу ключа (№ 184: мутант должен отличаться)
    "code_0n_instead_of_0d": [('code, cond, txt = "AL-DEC-0д"', 'code, cond, txt = "AL-DEC-0н"')],
    "table_before_key": [('    tmp.replace(ckpt)                                   # ключ — первым\n    (rep / DEC).write_text(tx, encoding="utf-8")\n', '    (rep / DEC).write_text(tx, encoding="utf-8")\n    tmp.replace(ckpt)\n')],
    "n_from_other_key": [('n=cp[REG.KEY]["n"], n_wide=cp[REG.KEY]["n_wide"])', 'n=cp["S.TA.registered"]["n"] + 1, n_wide=cp[REG.KEY]["n_wide"])')],
}


@pytest.mark.parametrize("name", sorted(MUT))
def test_mutation_is_caught(tmp_path, name):
    assert problems(H.mutant(E, tmp_path / "m", *MUT[name]), tmp_path / "w") != []


def test_mutation_check_does_not_compare_table_is_caught(tmp_path):
    m = H.mutant(E, tmp_path / "m", ('    bad = ["DEC-0: таблица ≠ dec0 по ключам"] * (not (p.exists() and p.read_text(encoding="utf-8") == tx))\n', "    bad = []\n"))
    rep, ck = build(tmp_path / "w")
    E.write_dec0(rep, ck)
    (rep / "S_AL_DEC.csv").write_text((rep / "S_AL_DEC.csv").read_text(encoding="utf-8").replace("AL-DEC-0д", "AL-DEC-1", 1), encoding="utf-8")
    assert E.check(rep, ck) != [] and not any("таблица ≠ dec0" in b for b in m.check_dec0(rep, ck))


def test_mutation_check_writes_is_caught_AL_M9(tmp_path):
    m = H.mutant(E, tmp_path / "m", ("    bad = check_dec0(rep, ckpt)\n    return bad", '    bad = check_dec0(rep, ckpt)\n    (rep / "S_AL_REPORT.md").write_text("x", encoding="utf-8")\n    return bad'))
    rep, ck = build(tmp_path / "w")
    E.write_dec0(rep, ck)
    assert E.check(rep, ck) == [] and any("AL-M9" in b for b in m.check(rep, ck))


def test_mutation_admitted_outcome_not_refused_is_caught(tmp_path):
    m = H.mutant(E, tmp_path / "m", ('and own.get("n") == own.get("n_base") and own.get("n_wide") == own.get("n_wide_base") ', ""))
    rep, ck = build(tmp_path / "w", regk=dict(REGK, n=882, n_wide=3469))
    m.write_dec0(rep, ck)                                                           # мутант записал исход при выросшем N
    rep2, ck2 = build(tmp_path / "w2", regk=dict(REGK, n=882, n_wide=3469))
    with pytest.raises(SystemExit):
        E.write_dec0(rep2, ck2)
