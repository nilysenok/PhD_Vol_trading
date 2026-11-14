"""S-TA-RUN, тестировщик: мутации `ta_run.py` (TA-M7: rck не перезаписан, S-TA1 сверен с rck побитно до любой записи; реестр до прогноза — № 30, TA-M13; перезапись выходов отказана; лимит 600 с).
Мутант = копия исходника с одной правкой (`H.mutant`); детектор на честном модуле пуст, на мутанте непуст. `ta_core.inputs/series` подменены, RV не читается."""
import time

import numpy as np
import pytest

import test_s18_ta_reg_h as H
import test_s18_ta_run_h as R
from test_s18_ta_reg_h import untouched  # noqa: F401
from test_s18_ta_run import GATE, nest_problems
from test_s18_ta_run_h import RUN

GATE_MUT = {     # имя детектора → правка
    "no_admission": ("if not REG.admitted(cp.get(REG.SYN)):", "if False:"),
    "no_registration": ("if REG.KEY not in cp:", "if False:"),
    "check_red": ("bad = REG.check()\n    if bad:", "bad = REG.check()\n    if False:"),
    "id_missing_in_registry": ("        REG.require(i)", "        pass"),
    "rck_sha_differs": ("if rck_sha() != RCK_SHA16:", "if False:"),
    "existing_output_blocks_all": ("        if (OUT / (\"%s.parquet\" % nm)).exists():", "        if False:"),
}


@pytest.mark.parametrize("name", sorted(GATE_MUT))
def test_mut_gate_is_caught(tmp_path, monkeypatch, name):
    m = H.mutant(RUN, tmp_path / "m", GATE_MUT[name])
    assert GATE[name](m, tmp_path / "bad", monkeypatch) != []


def test_mut_gate_not_called_before_run_is_caught(tmp_path, monkeypatch):     # реестр до прогноза (№ 30, TA-M13): без gate прогон идёт при отсутствии допуска
    m = H.mutant(RUN, tmp_path / "m", ("def run(which: str) -> dict:\n    gate()\n", "def run(which: str) -> dict:\n"))
    assert GATE["no_admission"](m, tmp_path / "bad", monkeypatch) != [] and GATE["no_registration"](m, tmp_path / "bad2", monkeypatch) != []


def overwrite_problems(mod, tp, mp):
    r = R.rig(tp, mp, mod)
    r["d"].mkdir()
    (r["d"] / "ta.parquet").write_bytes(b"x")
    try:
        mod.run("ta")
    except SystemExit:
        return ["файл изменён"] * ((r["d"] / "ta.parquet").read_bytes() != b"x")
    return ["перезапись допущена"]


def order_problems(mod, tp, mp):
    r = R.rig(tp, mp, mod)
    try:
        mod.run("all")
    except SystemExit as e:
        return ["отказ: %s" % e]
    return ["порядок прогона %s" % r["calls"]] * (r["calls"] != ["TA1", "TA", "TAC", "TAX", "TAP"])


def not_nested_problems(mod, tp, mp):
    """S-TA1 с порчей F на 1 ulp (вложение побитовое): стоп, ни одного файла в каталоге выходов, ни один ряд не считан (R.G2)."""
    r = R.rig(tp, mp, mod)
    orig = R.CORE.series

    def bad(kind, rv, M=None, C=None, inp=None):
        s = orig(kind, rv, M, C, inp)
        if kind == "TA1":
            s["F"] = s["F"].copy()
            s["F"][5] = np.nextafter(s["F"][5], np.inf)
        return s
    mp.setattr(R.CORE, "series", bad)
    try:
        mod.run("all")
    except SystemExit:
        return ["записано: %s" % sorted(p.name for p in r["d"].glob("*"))] * bool(list(r["d"].glob("*")))
    return ["вложение не проверено"]


def rck_changed_problems(mod, tp, mp):
    r = R.rig(tp, mp, mod)
    orig = R.CORE.series

    def touching(kind, rv, M=None, C=None, inp=None):
        if kind == "TA":
            r["p"].write_bytes(r["p"].read_bytes() + b"x")
        return orig(kind, rv, M, C, inp)
    mp.setattr(R.CORE, "series", touching)
    try:
        mod.run("ta")
    except SystemExit:
        return ["файл записан при изменённом rck"] * bool(list(r["d"].glob("*")))
    return ["изменение rck не замечено"]


def limit_problems(mod, tp, mp):
    r = R.rig(tp, mp, mod)
    orig = R.CORE.series
    mp.setattr(mod, "LIMIT", 1)
    mp.setattr(R.CORE, "series", lambda kind, *a, **kw: (time.sleep(2.5) if kind == "TA" else None, orig(kind, *a, **kw))[1])
    try:
        mod.run("ta")
    except SystemExit as e:
        return [] if "дольше" in str(e) else ["не то: %s" % e]
    return ["лимит не сработал"]


def nonfinite_problems(mod, tp, mp):
    r = R.rig(tp, mp, mod)
    orig = R.CORE.series

    def broken(kind, rv, M=None, C=None, inp=None):
        s = orig(kind, rv, M, C, inp)
        if kind == "TA":
            s["F"] = s["F"].copy()
            s["F"][3] = np.nan
        return s
    mp.setattr(R.CORE, "series", broken)
    try:
        mod.run("ta")
    except SystemExit:
        return ["файл записан"] * bool(list(r["d"].glob("*")))
    return ["NaN в F допущен"]


RUN_MUT = {
    "overwrite_allowed": ('if (OUT / ("%s.parquet" % nm)).exists():', "if False:", overwrite_problems),
    "ta1_nest_check_off": ('    if bad:\n        raise SystemExit("ta_run: S-TA1 не вложен', '    if False:\n        raise SystemExit("ta_run: S-TA1 не вложен', not_nested_problems),
    "rck_change_not_noticed": ("if rck_sha() != before or before != RCK_SHA16:", "if False:", rck_changed_problems),
    "limit_off": ("signal.alarm(LIMIT)", "signal.alarm(0)", limit_problems),
    "nonfinite_F_allowed": ("if not (np.isfinite(df[\"F\"]).all() and (df[\"F\"] > 0).all()):", "if False:", nonfinite_problems),
}


@pytest.mark.parametrize("name", sorted(RUN_MUT))
def test_mut_run_is_caught(tmp_path, monkeypatch, name):
    old, new, det = RUN_MUT[name]
    assert det(RUN, tmp_path / "ok", monkeypatch) == []
    m = H.mutant(RUN, tmp_path / "m", (old, new))
    assert det(m, tmp_path / "bad", monkeypatch) != []


def test_mut_ta1_computed_without_series_path_is_caught(tmp_path, monkeypatch):     # TA-M7: вложение сверяется с rck самим же rck (тавтология) — ряд TA1 не считается боевым путём
    def det(mod, tp, mp):
        r = R.rig(tp, mp, mod)
        try:
            mod.run("tap")
        except SystemExit as e:
            return ["отказ: %s" % e]
        return [] if r["calls"][:1] == ["TA1"] else ["TA1 не считан боевым путём: %s" % r["calls"]]
    assert det(RUN, tmp_path / "ok", monkeypatch) == []
    m = H.mutant(RUN, tmp_path / "m", ('nest_bad(CORE.series("TA1", inp["rv"], inp=inp), rck, inp)', 'nest_bad(dict(pi=rck["pi"].to_numpy(), X1=rck["X1_R"].to_numpy(), F=rck["F"].to_numpy()), rck, inp)'))
    assert det(m, tmp_path / "bad", monkeypatch) != []


def test_mut_rck_recomputed_by_run_is_caught(tmp_path, monkeypatch):     # TA-M7: «пересчитан» — прогон дописывает rck своими рядами
    def det(mod, tp, mp):
        r = R.rig(tp, mp, mod)
        before = H.sha(r["p"])
        try:
            mod.run("ta")
        except SystemExit:
            return []
        return ["rck изменён и допущен"] * (H.sha(r["p"]) != before)
    assert det(RUN, tmp_path / "ok", monkeypatch) == []
    m = H.mutant(RUN, tmp_path / "m", ('        tmp = p.with_suffix(".tmp")\n', '        df.to_parquet(RCK, index=False)\n        tmp = p.with_suffix(".tmp")\n'))
    assert det(m, tmp_path / "bad", monkeypatch) != []


NEST_MUT = {     # TA-M7: S-TA1 против rck — строгость
    "pi_not_compared": [('for name, got, col in (("pi", ser["pi"], "pi"), ("X1", ser["X1"], "X1_R"), ("F", ser["F"], "F")):', 'for name, got, col in (("X1", ser["X1"], "X1_R"), ("F", ser["F"], "F")):')],
    "X1_not_compared": [('("X1", ser["X1"], "X1_R"), ', "")],
    "F_not_compared": [(', ("F", ser["F"], "F")):', "):")],
    "bitwise_by_allclose": [("return np.asarray(a, float).tobytes() == np.asarray(b, float).tobytes()", "return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-8, atol=0))")],
    "rv_not_bitwise": [("if a.tobytes() != b.tobytes():", 'if c != "rv" and a.tobytes() != b.tobytes():')],
    "dates_not_compared": [('for c, got in (("d", inp["d"]), ("t_plus", inp["t_plus"]), ("rv", inp["rv"])):', 'for c, got in (("rv", inp["rv"]),):')],
}


@pytest.mark.parametrize("name", sorted(NEST_MUT))
def test_mut_nest_bad_is_caught(tmp_path, name):
    assert nest_problems(RUN) == []
    m = H.mutant(RUN, tmp_path / "m", *NEST_MUT[name])
    assert nest_problems(m) != []
