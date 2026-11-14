"""TA-CORE: проверки гейтов C.G1 (--check-nest), C.G4 (--check-inputs); C.G3 (--check-known) — `ta_core_known.py`, C.G2 (--check-pit) — `ta_core_pit.py`. ТОЛЬКО ЧТЕНИЕ:
sha256 входов, выходов `TA/`, CHECKPOINT и реестра до и после совпадают (TA-M10). Рекурсию вызывают боевым путём (`ta_core.series`, `ta_core.recurse`).
Реальная RV — только в C.G1 и только для TA1 и TA при a := 1 (вход самой рекурсии S-RCK): S-TA, S-TAC, S-TAX, S-TAP с реальной активностью на реальной RV не считаются."""
from __future__ import annotations

import ast
import hashlib
import sys

import numpy as np
import pandas as pd

from models_v2.s15 import de_e1_state as E1
from models_v2.s18 import ta_core as T
from models_v2.s18 import ta_core_known as K
from models_v2.s18 import ta_spec_chk as S

ROOT = T.ROOT
ACT_SHA = "d1fb6ada943a7137"
WATCH = [T.RCK, T.ACT, *T.X1S, T.W5G, ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"]
FORBIDDEN = {"fit_month", "fit_r", "walk", "beta_gap", "roll"}
eq = K.eq


def state() -> dict:
    ps = WATCH + sorted((ROOT / "data/regen/harj_struct/TA").glob("*")) + sorted((ROOT / "docs/otchety/harj_struct").glob("S_TA_*"))
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in ps if p.is_file()}


def check_nest() -> list:
    """Реальная RV — только TA1 и TA с a := 1; TAC (ā := 1), TAX (b := 0), TAP (a^P := a) — на синтетике Y = F_S-RCK·Z."""
    bad, X = [], T.inputs(rv=True)
    rck, n = pd.read_parquet(T.RCK), X["n"]
    if not (eq(X["rv"], rck["rv"]) and eq(X["d"], rck["d"].values) and eq(X["t_plus"], rck["t_plus"].values)):
        return ["d, t_plus, rv ≠ rck.parquet"]
    ref = E1.run(X["rv"], X["M"], X["C"], X["s"], X["d"], X["t_plus"])
    out = {"TA1": T.series("TA1", X["rv"], inp=X), "TA": T.series("TA", X["rv"], inp=dict(X, a=np.ones(n)))}
    for kind, r in out.items():
        ok = eq(r["pi"], rck["pi"]) and eq(r["X1"], rck["X1_R"]) and eq(r["F"], rck["F"]) and eq(r["pi"], ref["pi"]) and eq(r["alpha"][:, 0], ref["a0"]) and eq(r["alpha"][:, 1], ref["a1"])
        bad += [] if ok else ["%s при a := 1 ≠ rck / de_e1_state.run" % kind]
    Y = rck["F"].to_numpy() * np.random.default_rng(5).lognormal(-0.1, 0.45, n)
    X0 = T.inputs()
    base, keep = T.series("TA1", Y, inp=X0), T.BGRID
    try:
        T.BGRID = (0.0,)
        tax = T.series("TAX", Y, inp=X0)
    finally:
        T.BGRID = keep
    ta = T.series("TA", Y, inp=X0)
    nest = {"TAC (ā := 1)": (T.series("TAC", Y, inp=dict(X0, a=np.ones(n))), base), "TAX (b := 0)": (tax, base),
            "TAP (a^P := a)": (T.series("TAP", Y, inp=dict(X0, ash=X0["a"].copy())), ta)}
    for nm, (r, want) in nest.items():
        bad += [] if all(eq(r[k], want[k]) for k in ("pi", "X1", "F", "alpha", "b")) else ["%s ≠ %s" % (nm, "S-TA" if want is ta else "S-TA1")]
    bad += ["S-TAP с реальным a_shift совпал с S-TA: часы не действуют"] if eq(ta["pi"], T.series("TAP", Y, inp=X0)["pi"]) else []
    orig = T.alpha_eff
    try:
        T.alpha_eff = lambda a, m: 1.0 - (1.0 - a) ** m           # TA-M4: без ветки a = 1
        mut = T.series("TA", X["rv"], inp=dict(X, a=np.ones(n)))
    finally:
        T.alpha_eff = orig
    bad += [] if not eq(mut["pi"], rck["pi"]) else ["мутант TA-M4 (без ветки a = 1) не пойман"]
    print("вложение: TA1 и TA (a := 1) = rck.pi, X1_R, F и de_e1_state.run (π, α) побитно на реальной RV, n = %d; TAC (ā := 1) и TAX (b := 0) = TA1, TAP (a^P := a) = TA на синтетике; "
          "мутант без ветки a = 1 ≠ (maxΔπ = %.2e)" % (n, float(np.abs(mut["pi"] - rck["pi"].to_numpy()).max())))
    return bad


def scan(src: str) -> list:
    """AST: вызовы fit_month, fit_r, walk, beta_gap, np.roll и импорт x1_w5_gap / r_walk."""
    hit = []
    for nd in ast.walk(ast.parse(src)):
        if isinstance(nd, ast.Call):
            f = nd.func
            nm = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            hit += [nm] if nm in FORBIDDEN else []
        if isinstance(nd, (ast.Import, ast.ImportFrom)):
            names = [x.name for x in nd.names] + [getattr(nd, "module", None) or ""]
            hit += [x for x in names if "x1_w5_gap" in x or "r_walk" in x]
    return hit


def expected(rv, X, src):
    """Эталон вида по заявленному источнику часов (`ta_run_ref`); TAX — база TA1 при b := 0."""
    ab = T.abar_of(X)
    mult = {"one": None, "a": lambda i, j: X["a"][j], "ash": lambda i, j: X["ash"][j], "abar": lambda i, j: ab[i, X["s"][j]]}[src]
    return S.ta_run_ref(rv, X["M"], X["C"], X["s"], X["d"], X["t_plus"], mult=mult)["pi"]


def sources_bad(rv, X) -> list:
    want, keep, bad = {"TA1": "one", "TA": "a", "TAP": "ash", "TAC": "abar", "TAX": "one"}, T.BGRID, []
    for kind, src in want.items():
        T.BGRID = (0.0,) if kind == "TAX" else keep
        try:
            bad += [] if eq(T.series(kind, rv, inp=X)["pi"], expected(rv, X, src)) else [kind]
        finally:
            T.BGRID = keep
    return bad


def check_inputs() -> list:
    bad, X = [], T.inputs()
    rck, act = pd.read_parquet(T.RCK), pd.read_parquet(T.ACT, columns=["a_clock", "a_shift"])
    x1 = pd.concat([pd.read_parquet(p, columns=["d", "M", "s"]) for p in T.X1S]).sort_values("d").reset_index(drop=True)
    tp, d = pd.DatetimeIndex(rck["t_plus"]), pd.DatetimeIndex(rck["d"])
    pairs = {"C": rck["C"], "beta": rck["beta_gap"], "on": rck["refit_date"].notna() & (pd.read_parquet(T.W5G)["gap"] == 1), "M": x1["M"], "s": x1["s"],
             "a": act["a_clock"].loc[tp], "ash": act["a_shift"].loc[tp], "q": np.log(act["a_clock"].loc[d])}
    bad += ["вход %s ≠ источнику" % k for k, v in pairs.items() if not eq(X[k], np.asarray(v))]
    bad += [] if not any(np.isnan(X[k]).any() for k in ("a", "ash", "q")) else ["пропуски активности"]
    try:
        T._need(np.array([1.0, np.nan]), d, "a_clock")
        bad.append("пропуск активности не вызывает отказ")
    except SystemExit:
        pass
    sha = hashlib.sha256(T.ACT.read_bytes()).hexdigest()[:16]
    bad += [] if sha == ACT_SHA else ["sha act.parquet %s ≠ %s" % (sha, ACT_SHA)]
    rv, *_, Xs = K.synth()
    bad += ["источник часов вида %s не по заявленному" % k for k in sources_bad(rv, Xs)]
    orig = dict(T.KINDS)
    for kind, wrong in (("TA", "ash"), ("TAP", "a"), ("TAC", "a"), ("TA1", "a")):          # TA-M16
        T.KINDS = {**orig, kind: wrong}
        try:
            bad += [] if kind in sources_bad(rv, Xs) else ["мутант TA-M16 (%s ← %s) не пойман" % (kind, wrong)]
        finally:
            T.KINDS = orig
    src = (ROOT / "models_v2/s18/ta_core.py").read_text(encoding="utf-8")
    bad += ["ta_core.py вызывает %s" % ", ".join(sorted(set(scan(src))))] if scan(src) else []
    for bit in ("fit_month(1)", "np.roll(a, 1)", "x1_w5_gap.walk(1)", "beta_gap(1)", "fit_r(1)", "import models_v2.s16.x1_w5_gap"):
        bad += [] if scan(src + "\n" + bit + "\n") else ["мутант AST «%s» не пойман" % bit]
    print("входы: C, β, refit_date = rck; M, s = x1; a, ash, q = act (0 пропусков), sha act = %s; источники часов TA←a, TAP←ash, TAC←ā(a), TA1←1, TAX←TA1; "
          "мутанты TA-M16, AST (fit_month, fit_r, walk, beta_gap, np.roll, импорт x1_w5_gap) пойманы" % ACT_SHA)
    return bad


def main(argv: list, mod=None) -> int:
    """mod — проверяемый модуль ta_core (по умолчанию импортированный); проверки и ta_core_known / ta_core_pit работают именно с ним."""
    global T
    from models_v2.s18 import ta_core_pit as P
    T = K.T = P.T = mod or T
    fun = {"--check-nest": check_nest, "--check-known": K.check_known, "--check-inputs": check_inputs, "--check-pit": P.check_pit}
    keys = [a for a in argv if a in fun]
    if not keys:
        raise SystemExit("укажите режим: " + ", ".join(fun))
    t0, bad = state(), []
    for k in keys:
        b = fun[k]()
        print("%s: %s" % (k, "ok" if not b else "FAIL " + "; ".join(b)))
        bad += b
    if t0 != state():
        bad.append("проверка изменила файлы (sha256 до ≠ после)")
        print("FAIL: sha256 выходов до и после различаются")
    else:
        print("sha256 входов, выходов TA/, CHECKPOINT и реестра до и после равны (%d файлов)" % len(t0))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
