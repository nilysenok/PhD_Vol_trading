"""S-AM-RUN, тестировщик: мутации `am_run.py` (AM-M5: rck не перезаписан, S-AMT сверен с rck; остальные ряды — без `amt.parquet` не пишутся; реестр до прогноза — № 30; порядок «первым S-AMT»; лимит 120 с).
Мутант = копия исходника с одной правкой (`H.mutant`); детектор на честном модуле пуст, на мутанте непуст. `run_one` подменён, RV t⁺ не читается."""
import time

import pytest

import test_s18_am_reg_h as H
from test_s18_am_reg_h import RUN, untouched  # noqa: F401
from test_s18_am_reg_run import GATE, nest_problems

SAME = 'if nm != "amt" and (not (OUT / "amt.parquet").exists() or nest_bad(pd.read_parquet(OUT / "amt.parquet"), rck)):'
CALL = '(not (OUT / "amt.parquet").exists() or nest_bad(pd.read_parquet(OUT / "amt.parquet"), rck))'
GATE_MUT = {     # имя детектора → правка
    "no_admission": ("if not REG.admitted(cp.get(REG.SYN)):", "if False:"),
    "no_registration": ("if REG.KEY not in cp:", "if False:"),
    "check_red": ("bad = REG.check()\n    if bad:", "bad = REG.check()\n    if False:"),
    "id_missing_in_registry": ("        REG.require(i)", "        pass"),
    "rck_sha_differs": ("if rck_sha() != RCK_SHA16:", "if False:"),
    "am_without_amt": (SAME, "if False:"),
    "amp_without_amt": (SAME, "if False:"),
    "am_with_perturbed_amt": (CALL, '(not (OUT / "amt.parquet").exists())'),
}


@pytest.mark.parametrize("name", sorted(GATE_MUT))
def test_mut_gate_and_amt_dependence_is_caught(tmp_path, monkeypatch, name):
    m = H.mutant(RUN, tmp_path / "m", GATE_MUT[name])
    assert GATE[name](m, tmp_path / "bad", monkeypatch) != []


def test_mut_gate_not_called_before_run_is_caught(tmp_path, monkeypatch):     # реестр до прогноза (№ 30): без gate прогон идёт при отсутствии допуска
    m = H.mutant(RUN, tmp_path / "m", ("    gate()\n    names", "    names"))
    assert GATE["no_admission"](m, tmp_path / "bad", monkeypatch) != [] and GATE["no_registration"](m, tmp_path / "bad2", monkeypatch) != []


def overwrite_problems(mod, tp, mp):
    r = H.rig(tp, mp, mod)
    r["d"].mkdir()
    (r["d"] / "amt.parquet").write_bytes(b"x")
    try:
        mod.run("amt")
    except SystemExit:
        return ["файл изменён"] * ((r["d"] / "amt.parquet").read_bytes() != b"x")
    return ["перезапись допущена"]


def order_problems(mod, tp, mp):
    r = H.rig(tp, mp, mod)
    try:
        mod.run("all")
    except SystemExit as e:
        return ["отказ: %s" % e]
    return ["порядок прогона %s" % r["calls"]] * (r["calls"] != ["AMT", "AM", "AMX", "AMP"])


def not_nested_problems(mod, tp, mp):
    """S-AMT с порчей λ* на 1e-12 (вложение строгое): стоп, ни одного файла в каталоге выходов (R.G2)."""
    r = H.rig(tp, mp, mod)
    bad = r["frames"]["AMT"].copy()
    bad.loc[bad["lam"] > 0, "lam"] *= 1 + 1e-12
    mp.setattr(mod, "run_one", lambda kind: bad)
    try:
        mod.run("amt")
    except SystemExit:
        return ["записано: %s" % sorted(p.name for p in r["d"].glob("*"))] * bool(list(r["d"].glob("*")))
    return ["вложение не проверено"]


def rck_changed_problems(mod, tp, mp):
    r = H.rig(tp, mp, mod)
    mp.setattr(mod, "run_one", lambda kind: r["p"].write_bytes(r["p"].read_bytes() + b"x") and r["frames"]["AMT"].copy())
    try:
        mod.run("amt")
    except SystemExit:
        return ["файл записан при изменённом rck"] * bool(list(r["d"].glob("*")))
    return ["изменение rck не замечено"]


def limit_problems(mod, tp, mp):
    r = H.rig(tp, mp, mod)
    mp.setattr(mod, "LIMIT", 1)
    mp.setattr(mod, "run_one", lambda kind: time.sleep(2.5) or r["frames"]["AMT"].copy())
    try:
        mod.run("amt")
    except SystemExit as e:
        return [] if "дольше" in str(e) else ["не то: %s" % e]
    return ["лимит не сработал"]


RUN_MUT = {
    "overwrite_allowed": ("if p.exists():", "if False:", overwrite_problems),
    "amt_not_first": ('NAMES = {"amt": "AMT", "am": "AM", "amx": "AMX", "amp": "AMP"}', 'NAMES = {"am": "AM", "amt": "AMT", "amx": "AMX", "amp": "AMP"}', order_problems),
    "amt_nest_check_off": ('if nm == "amt":', "if False:", not_nested_problems),
    "amt_written_before_nest_check": ('        if nm == "amt":\n            bad = nest_bad(df, rck)', '        df.to_parquet(p, index=False)\n        if nm == "amt":\n            bad = nest_bad(df, rck)', not_nested_problems),
    "rck_change_not_noticed": ("if rck_sha() != before or before != RCK_SHA16:", "if False:", rck_changed_problems),
    "limit_off": ("signal.alarm(LIMIT)", "signal.alarm(0)", limit_problems),
}


@pytest.mark.parametrize("name", sorted(RUN_MUT))
def test_mut_run_is_caught(tmp_path, monkeypatch, name):
    old, new, det = RUN_MUT[name]
    assert det(RUN, tmp_path / "ok", monkeypatch) == []
    m = H.mutant(RUN, tmp_path / "m", (old, new))
    assert det(m, tmp_path / "bad", monkeypatch) != []


NEST_MUT = {     # AM-M5: S-AMT против rck — строгость и допуск
    "rel_1e6": [("REL = 1e-8", "REL = 1e-6")],
    "w_not_compared": [('exact = ["lam"] + [c for c in rck.columns if c.startswith("w_")]', 'exact = ["lam"]')],
    "lam_w_by_allclose": [("np.array_equal(df[c].to_numpy(float), rck[c].to_numpy(float), equal_nan=True)", "np.allclose(df[c].to_numpy(float), rck[c].to_numpy(float), equal_nan=True)")],
    "C_not_compared": [('for c in ("F", "C", "pi"):', 'for c in ("F", "pi"):')],
    "pi_not_compared": [('for c in ("F", "C", "pi"):', 'for c in ("F", "C"):')],
    "F_not_compared": [('for c in ("F", "C", "pi"):', 'for c in ("C", "pi"):')],
    "before_inclusion_not_bitwise": [(' or df["F"].to_numpy()[off].tobytes() != rck["F"].to_numpy()[off].tobytes():', ":")],
    "active_flags_not_compared": [('not np.array_equal(df["active"].to_numpy(bool), ~off) or ', "")],
    "rv_not_bitwise": [("if a.tobytes() != b.tobytes():", 'if c != "rv" and a.tobytes() != b.tobytes():')],
    "refit_months_not_compared": [('if not np.array_equal(pd.to_datetime(df["refit_R"]).dropna().unique(), pd.to_datetime(rck["refit_R"]).dropna().unique()):', "if False:")],
}


@pytest.mark.parametrize("name", sorted(NEST_MUT))
def test_mut_nest_bad_is_caught(tmp_path, name):
    assert nest_problems(RUN) == []
    m = H.mutant(RUN, tmp_path / "m", *NEST_MUT[name])
    assert nest_problems(m) != []
