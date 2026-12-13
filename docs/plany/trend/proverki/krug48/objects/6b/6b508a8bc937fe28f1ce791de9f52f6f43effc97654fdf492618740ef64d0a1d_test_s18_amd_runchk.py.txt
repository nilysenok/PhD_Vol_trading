"""AMD-T2, тестировщик: `amd_run` — состав reps.parquet (G3.1), λ_fix по правилу, медленная сверка прохода L3 с сохранённой строкой (М3, AMD_SLOW=1), сторож записи в реестр (М10).
Состав: 9 ступеней × {mem, null} × {AM, AMT} × r 0…7 = 288 строк (выписано здесь независимо от `amd_run`). Пишется только в tmp_path; реальная RV не читается (pyarrow-сторож T1)."""
import ast
import json
import os

import numpy as np
import pandas as pd
import pytest

import test_s18_amd_h as H
import test_s18_amd_t2h as T

SLOW = os.environ.get("AMD_SLOW") == "1"
WANT = {(s, sc, k, r) for s in T.ORDER for sc in ("mem", "null") for k in ("AM", "AMT") for r in range(8)}
WRITERS = {"write_text", "write_bytes", "to_csv", "to_parquet", "to_json", "touch", "unlink", "replace", "rename"}
REG = ("CHECKPOINT", "ALL_TRIALS", "CHECKS", "WATCH")


def AR():
    import torch  # noqa: F401  (первым, класс № 152)
    from models_v2.s18 import amd_run
    return amd_run


@pytest.fixture(scope="module", autouse=True)
def _env():
    H.spy_on()
    yield
    H.spy_off()
    T.cleanup()


def real() -> pd.DataFrame:
    import pyarrow.parquet as pq
    return pd.read_parquet(T.REPS, columns=pq.read_schema(T.REPS).names)


def run_check(tmp_path, df):
    ar = AR()
    out = tmp_path / "AMD"
    out.mkdir(exist_ok=True)
    df.to_parquet(out / "reps.parquet")
    old = ar.OUT
    ar.OUT = out
    try:
        return ar.check()
    finally:
        ar.OUT = old


def test_reps_composition_is_288_rows_9_steps():
    df = real()
    assert len(df) == 288 and set(zip(df["step"], df["scen"], df["kind"], df["r"])) == WANT and set(AR().AK.STEPS) == set(T.ORDER)


def test_real_reps_check_ok_and_registry_untouched():
    before = T.sig([T.CP, T.TR, T.REPS])
    assert AR().check() == []
    assert T.sig([T.CP, T.TR, T.REPS]) == before


def test_check_catches_dropped_row_wrong_key_wrong_step_and_nan(tmp_path):
    df = real()
    assert run_check(tmp_path, df) == []
    assert any("состав" in b for b in run_check(tmp_path, df.drop(index=5)))
    assert any("состав" in b for b in run_check(tmp_path, df[df["step"] != "D-tie"]))
    assert any("ключ кода" in b for b in run_check(tmp_path, df.assign(code_key="deadbeef")))
    assert any("≠ объявленной" in b for b in run_check(tmp_path, df.assign(lam=np.where(df["step"] == "L2", 0.01, df["lam"]))))
    assert any("не конечные" in b for b in run_check(tmp_path, df.assign(Q_fr=np.where(df.index == 7, np.nan, df["Q_fr"]))))
    assert any("λ_fix" in b for b in run_check(tmp_path, df.assign(lam_fix=0.01)))


def test_lam_fix_of_rule_tie_decoys_zero():
    ar = AR()
    row = lambda s, sc, k, ls: dict(step=s, scen=sc, kind=k, lam_star=json.dumps(ls))    # noqa: E731
    dec = [row("L2", "mem", "AM", [0.001] * 9), row("L3", "null", "AM", [0.001] * 9), row("L3", "mem", "AMT", [0.001] * 9)]
    assert ar.lam_fix_of([row("L3", "mem", "AM", [0.1] * 4 + [0.01] * 4)] + dec) == 0.1
    assert ar.lam_fix_of([row("L3", "mem", "AM", [0.1] * 3 + [0.01] * 5 + [0.0] * 4)] + dec) == 0.01
    with pytest.raises(SystemExit):
        ar.lam_fix_of([row("L3", "mem", "AM", [0.0] * 5 + [0.1] * 2)] + dec)     # нулевая мода — отказ
    with pytest.raises(SystemExit):
        ar.lam_fix_of(dec)


def registry_writes(src: str) -> list:
    """М10: вызовы записи, в тексте которых есть CHECKPOINT / ALL_TRIALS / CHECKS / WATCH (в т. ч. open(..., 'w'|'a'))."""
    bad = []
    for nd in ast.walk(ast.parse(src)):
        if not isinstance(nd, ast.Call):
            continue
        f = nd.func
        is_w = (isinstance(f, ast.Attribute) and f.attr in WRITERS) or (isinstance(f, ast.Name) and f.id == "open" and any(
            isinstance(a, ast.Constant) and isinstance(a.value, str) and set(a.value) & set("wax+") for a in nd.args[1:] + [k.value for k in nd.keywords]))
        if is_w and any(t in ast.unparse(nd) for t in REG):
            bad.append(ast.unparse(nd))
    return bad


def test_no_amd_module_writes_checkpoint_or_registry():
    for name, p in H.amd_sources().items():
        assert registry_writes(p.read_text(encoding="utf-8")) == [], name


def test_mut_registry_write_in_write_phase_is_caught_by_scanner():
    src = (T.ROOT / "models_v2/s18/amd_run.py").read_text(encoding="utf-8")
    for inj in ('(ROOT / "docs/otchety/harj_x1/CHECKPOINT.json").write_text("{}", encoding="utf-8")', 'open(ROOT / CHECKS[1], "a").write("x")', 'pd.DataFrame().to_csv(ROOT / CHECKS[1])'):
        assert registry_writes(src.replace("def write() -> pd.DataFrame:\n", "def write() -> pd.DataFrame:\n    " + inj + "\n", 1)), inj


@pytest.mark.skipif(not SLOW, reason="AMD_SLOW=1: пересчёт одного прохода L3 (~10 с)")
def test_slow_L3_row_equals_saved_bitwise_and_mutants_differ(monkeypatch):
    """М3: проход L3 / «память» / AM / r = 0 боевым путём = строка reps.parquet побитно; MIN_W = 1 (мутант правила «2 из 3») даёт другую строку."""
    ar = AR()
    df = real()
    lam_fix = float(df["lam_fix"].iloc[0])
    table = ar.AK.steps(lam_fix)
    w, y = ar.AW.world(), ar.AW.y_of("mem", 0)
    c = ar.AW.ctx("AM", y)
    saved = df[(df["step"] == "L3") & (df["scen"] == "mem") & (df["kind"] == "AM") & (df["r"] == 0)].iloc[0]
    row = ar.one_step("L3", table, "mem", "AM", 0, c, y, w)
    for k in ("Q_fr", "Q_x1", "Q_F", "Q_f0", "Q_or", "gam_c_med", "gam_p_med", "adm"):
        assert row[k] == saved[k], k
    assert row["theta_last"] == saved["theta_last"] and row["lam_star"] == saved["lam_star"]
    assert not ar.G.leaked(), "READ_LOG с rv"
    monkeypatch.setattr(ar.RW, "MIN_W", 1)
    bad = ar.one_step("L3", table, "mem", "AM", 0, c, y, w)
    assert (bad["Q_F"], bad["lam_star"]) != (saved["Q_F"], saved["lam_star"]), "MIN_W = 1 не меняет строку — тест неразличим"
