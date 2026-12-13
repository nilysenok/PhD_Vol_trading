"""AC-DX-T (Ж-271 п. 1, часть «реальные файлы»): выходы `AC_DX.csv`, `AC_DX_REPS.csv`, `AC_DX.md` против независимого оракула (`s18_ac_dx_helpers`, чтение `S_AL_SYN.csv`),
`--check` rc 0 и «только читает» (sha до/после: выходы, CHECKPOINT, реестр, S_AL_*, data/regen/harj_struct), 64 повтора на сценарий, агрегаты Y.* из поповторных строк до 1e-12.
Боевые файлы не пишутся (тесты с порчей — в копии дерева в tmp_path, `test_s18_ac_dx_tamper.py`). Тест в сеть не ходит."""
import hashlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import s18_ac_dx_helpers as H

HS = H.HS
OUTS = [HS / n for n in ("AC_DX.csv", "AC_DX_REPS.csv", "AC_DX.md")]


def csv_of(name="AC_DX.csv"):
    return pd.read_csv(HS / name, dtype=str)


def val(df):
    return dict(zip(df["key"], df["value"]))


def sha_tree():
    out = {}
    roots = [HS, H.ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", H.ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", H.ROOT / "data/regen/harj_struct"]
    for r in roots:
        for p in ([r] if r.is_file() else sorted(q for q in r.rglob("*") if q.is_file())):
            out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def run(*a):
    return subprocess.run([sys.executable, "-W", "ignore", "models_v2/s18/ac_dx.py", *a], cwd=H.ROOT, capture_output=True, text=True, timeout=600)


def test_check_rc0_and_changes_no_file():
    before = sha_tree()
    r = run("--check")
    assert r.returncode == 0, r.stdout + r.stderr
    assert sha_tree() == before


def test_check_rule_rc0_and_changes_no_file():
    before = sha_tree()
    r = run("--check-rule")
    assert r.returncode == 0 and "rule.verdict = подпись" in r.stdout, r.stdout + r.stderr
    assert sha_tree() == before


def test_64_repeats_per_scenario_in_input_and_in_reps_table():
    F = H.load_reps()
    for s in ("mem", "int", "null", "weak"):
        assert sorted(r for (sc, r) in F if sc == s) == list(range(64))
    lines = [x for x in (HS / "AC_DX_REPS.csv").read_text(encoding="utf-8").splitlines() if not x.startswith("#")]
    body = pd.read_csv(HS / "AC_DX_REPS.csv", comment="#", dtype=str, keep_default_na=False)
    assert len(lines) == 1 + 4 * 64 and body.groupby("scen").size().to_dict() == {"int": 64, "mem": 64, "null": 64, "weak": 64}
    assert all(sorted(g["r"].astype(int)) == list(range(64)) for _, g in body.groupby("scen"))


def test_y_aggregates_reproduced_from_repeats_independent_of_author_code():
    F, Y = H.load_reps(), val(csv_of_syn())
    gs = {"mem": 0.0027506422160194213, "int": 0.009391501795834312, "weak": 0.0002425164274928741}
    for s in gs:
        for p in ("old", "new"):
            for lv, m in (("e", "e"), ("efr", "efr")):
                x = [(F[(s, r)]["%s.AMT.%s" % (m, p)] - F[(s, r)]["%s.AM.%s" % (m, p)]) / gs[s] for r in range(64)]
                mean, sd = np.mean(x), np.std(x, ddof=1)
                hw = H.t95(64) * sd / 8
                key = "Y.%s.%s.share_%s" % (s, p, lv)
                assert abs(mean - float(Y[key + ".mean"])) < 1e-12 and abs(mean - hw - float(Y[key + ".lo"])) < 1e-12 and abs(sd - float(Y[key + ".sd"])) < 1e-12
    v = val(csv_of())
    assert float(v["G1.max_abs_diff"]) <= 1e-12 and float(v["G1.n_keys"]) > 200


def csv_of_syn():
    return pd.read_csv(HS / "S_AL_SYN.csv", dtype=str)


@pytest.mark.parametrize("scen", ["mem", "int", "null", "weak"])
def test_numbers_equal_independent_oracle(scen):
    F, v = H.load_reps(), val(csv_of())
    for lv, tag in (("F", "F"), ("F_fr", "F_fr")):
        s = H.series(F, scen, lv)
        names = {"d.AM": "d_AM", "d.AMT": "d_AMT", "a.old": "a_old", "a.new": "a_new", "inter": "inter"}
        for o, k in names.items():
            st = H.stats_of(s[o])
            base = "AC.%s.%s.%s." % (scen, tag, k)
            for a, b in (("mean", "mean"), ("sd", "sd"), ("median", "median"), ("q05", "q05"), ("q25", "q25"), ("q75", "q75"), ("q95", "q95"), ("min", "min"), ("max", "max"),
                         ("ci90_lo", "lo90"), ("ci90_hi", "hi90"), ("frac_lt0", "frac_neg"), ("frac_gt0", "frac_pos")):
                assert float(v[base + a]) == pytest.approx(st[b], abs=1e-12, rel=1e-12), base + a
        assert v["AC.%s.%s.answer" % (scen, tag)] == H.answer(s)
    F1, F0 = H.series(F, scen, "F"), H.series(F, scen, "F_fr")
    for o, k in (("d.AM", "d_AM"), ("a.new", "a_new"), ("inter", "inter")):
        assert float(v["AC.%s.layer.%s.mean" % (scen, k)]) == pytest.approx(float((F1[o] - F0[o]).mean()), abs=1e-12)
    assert float(v["AC.%s.layer.corr_a_new" % scen]) == pytest.approx(float(np.corrcoef(F0["a.new"], F1["a.new"])[0, 1]), abs=1e-12)


@pytest.mark.parametrize("scen", ["mem", "int", "null", "weak"])
def test_explanation_counts_from_reps_table_and_oracle(scen):
    F = H.load_reps()
    s1, s0 = H.series(F, scen, "F"), H.series(F, scen, "F_fr")
    up, down = s0["a.new"] > s0["a.old"], s1["a.new"] <= s1["a.old"]
    ab = (s1["d.AM"] < 0) & (s1["d.AMT"] < 0)
    body = pd.read_csv(HS / "AC_DX_REPS.csv", comment="#", dtype=str, keep_default_na=False)
    b = body[body["scen"] == scen].sort_values("r", key=lambda c: c.astype(int))
    got = [b[c].astype(int).to_numpy() for c in ("a_up_before", "a_down_after", "expl_both", "abs_better_both_F", "expl_and_abs")]
    for g, want in zip(got, (up, down, up & down, ab, up & down & ab)):
        assert g.tolist() == want.astype(int).tolist()


def test_expl_keys_unique_and_md_repeat_column_is_64():
    df = csv_of()
    assert df["key"].is_unique
    md = (HS / "AC_DX.md").read_text(encoding="utf-8")
    row = [x for x in md.splitlines() if x.startswith("| mem | ") and x.count("|") == 8 and "| 64 |" in x[:20]]
    assert row


def test_status_column_and_header_in_outputs():
    df = csv_of()
    assert set(df["status"]) == {"диагностика (Ж-271), из сохранённых повторов AL"}
    md = (HS / "AC_DX.md").read_text(encoding="utf-8")
    assert "диагностика (Ж-271), из сохранённых повторов AL" in md
    assert all(df[df["key"].str.startswith("input_sha256.")]["value"].str.len() == 64)
    rep = (HS / "AC_DX_REPS.csv").read_text(encoding="utf-8").splitlines()
    assert sum(x.startswith("# input_sha256 ") for x in rep) >= 5
