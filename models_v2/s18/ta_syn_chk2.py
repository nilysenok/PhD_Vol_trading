"""Проверки листа TA-SYN: Y.G2 (--check-rules: правила допуска не тронуты) и Y.G3 (--check-iso: синтетика не читает реальную RV). Только чтение; мутации — подменой атрибутов `ta_syn` в памяти (№ 43)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import ast
import inspect

import numpy as np
import pandas as pd

from models_v2.s18 import ta_syn as S
from models_v2.s18 import ta_syn_chk as K
from models_v2.s18 import ta_syn_rows as RW

LIT = dict(REPS=200, SHARE_MIN=0.15, NULL_MIN=-0.15, THR=0.005, ASTAR=0.05, KGRID=(1, 2, 3, 4), SEED=(20261114, 269))
CASES = [({1: 0.0, 2: 0.004, 3: 0.005, 4: 9.0}, (3, False)), ({1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}, (4, True)), ({1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9}, (1, False)),
         ({1: 0.001, 2: 0.0045, 3: 0.006, 4: 0.9}, (3, False)), ({1: 0.0, 2: 0.0049999, 3: 0.0, 4: 0.0}, (4, True))]


def _boom(*a, **k):
    raise AssertionError("процедура вызвана до выбора k")


def rules_bad(M=S) -> list:
    bad = ["%s = %r ≠ %r (литерал спецификации)" % (n, getattr(M, n), v) for n, v in LIT.items() if getattr(M, n) != v]
    bad += ["умолчание reps у %s = %r ≠ 200" % (f, inspect.signature(getattr(M, f)).parameters["reps"].default) for f in ("run", "admit", "plan") if inspect.signature(getattr(M, f)).parameters["reps"].default != 200]
    bad += ["choose(%s) = %s ≠ %s" % (g, M.choose(1.0, g), want) for g, want in CASES if M.choose(1.0, g) != want]
    try:
        with K.patched(M.T, "series", _boom), K.patched(M.T, "run", _boom), K.patched(M, "PROCS", 1):
            M.plan(2)
    except AssertionError as e:
        bad.append("plan: %s (k не по аналитическому разрыву до прохода)" % e)
    calls = [n.func.id for n in ast.walk(ast.parse(inspect.getsource(M.admit))) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    bad += [] if "plan" in calls and "run" in calls else ["admit не вызывает plan и run"]
    return bad


def bypass_bad(fn) -> list:
    """TA-M14: пересчёт обязан идти через `ta_syn.run` (→ `ta_core.series`)."""
    calls = []
    orig = S.run
    with K.patched(S, "run", lambda *a, **k: (calls.append(a), orig(*a, **k))[1]), K.patched(S, "PROCS", 1):
        fn()
    return [] if len(calls) >= 3 else ["пересчёт не идёт через ta_syn.run (вызовов %d)" % len(calls)]


def csv_rule() -> list:
    """k и k_bound в CSV = правилу по сохранённым разрывам g_C (в % Q_or)."""
    v = dict(zip(*(pd.read_csv(S.CSV)[c] for c in ("key", "value"))))
    k, bound = S.choose(1.0, {j: float(v["A.g_C_pct.k%d" % j]) / 100 for j in S.KGRID})
    print("CSV: k = %s (k_bound %s) по g_C %% Q_or: %s; правило даёт k = %d, k_bound %s" % (v["A.k"], v["A.k_bound"], [round(float(v["A.g_C_pct.k%d" % j]), 4) for j in S.KGRID], k, bound))
    return [] if (float(v["A.k"]), float(v["A.k_bound"])) == (k, float(bound)) else ["k в CSV ≠ правилу по g_C"]


def check_rules() -> list:
    bad = rules_bad()
    bad += bypass_bad(lambda: S.admit(2))
    bad += csv_rule()
    plan0 = S.plan

    def plan_by_output(reps=200):                 # TA-M18: k по выходу процедуры
        S.run("speed", 4, 1)
        return plan0(reps)

    muts = {"R = 100": ("REPS", 100), "порог 0,13": ("SHARE_MIN", 0.13), "порог −0,13": ("NULL_MIN", -0.13), "THR 0,004": ("THR", 0.004), "k по выходу процедуры": ("plan", plan_by_output),
            "k = argmax g_C": ("choose", lambda q, g: (max(g, key=g.get), False)), "умолчание R = 100 у run": None}
    for nm, spec in muts.items():
        if spec is None:
            old = S.run.__defaults__
            S.run.__defaults__ = (100,)
            try:
                caught = bool(rules_bad())
            finally:
                S.run.__defaults__ = old
        else:
            with K.patched(S, *spec):
                caught = bool(rules_bad())
        print("мутант TA-M18 «%s»: %s" % (nm, "пойман" if caught else "НЕ ПОЙМАН"))
        bad += [] if caught else ["мутант TA-M18 «%s» не пойман" % nm]
    miss = bypass_bad(lambda: [S.one(("speed", 1, 0))])
    print("мутант TA-M14 «проверка мимо ta_syn.run»: %s" % ("пойман" if miss else "НЕ ПОЙМАН"))
    return bad + ([] if miss else ["мутант TA-M14 не пойман"])


def trace(fn) -> dict:
    """Перехват `pd.read_parquet` (колонки `rv` не читаются — подставляется пустышка) и аргументов `series`; выполняет fn()."""
    rec = dict(rv=[], series=[], Y=[], err=None)
    rp, series, truth = pd.read_parquet, S.T.series, S.truth

    def read(path, *a, **k):
        cols = k.get("columns", a[1] if len(a) > 1 else None)
        if cols is not None and "rv" in list(cols):
            rec["rv"].append((str(path), list(cols)))
            return pd.DataFrame({c: np.zeros(2198) for c in cols})
        df = rp(path, *a, **k)
        rec["rv"] += [(str(path), "возвращена колонка rv")] if "rv" in df.columns else []
        return df

    def ser(kind, rv, *a, **k):
        rec["series"].append(np.array(rv, float))
        return series(kind, rv, *a, **k)

    def tru(*a, **k):
        out = truth(*a, **k)
        rec["Y"].append(np.array(out[0]))
        return out

    S._w.clear()
    try:
        with K.patched(pd, "read_parquet", read), K.patched(S.T, "series", ser), K.patched(S, "truth", tru):
            fn()
    except (SystemExit, Exception) as e:      # noqa: BLE001  пустышка вместо rv может сломать даты — нарушение уже записано
        rec["err"] = repr(e)[:80]
    S._w.clear()
    return rec


def viol(rec: dict) -> list:
    out = ["чтение rv: %s" % rec["rv"][0][0]] if rec["rv"] else []
    out += ["вход потерь рекурсии ≠ Y истины" for s in rec["series"] if not any(np.array_equal(s, y) for y in rec["Y"])][:1]
    return out + ([] if len(rec["series"]) == 5 else ["series вызван %d раз вместо 5" % len(rec["series"])])


def check_iso() -> list:
    bad = []
    for f in ("ta_syn.py", "ta_syn_rows.py"):
        tree = ast.parse((S.ROOT / "models_v2/s18" / f).read_text(encoding="utf-8"))
        hit = [n for n in ast.walk(tree) if (isinstance(n, ast.Constant) and n.value == "rv") or (isinstance(n, ast.keyword) and n.arg == "rv")]
        bad += ["%s: строка/аргумент rv (стр. %d)" % (f, hit[0].lineno)] if hit else []
    honest = trace(lambda: S.one(("speed", 1, 0)))
    bad += viol(honest) + (["честный путь упал: %s" % honest["err"]] if honest["err"] else [])
    print("AST: колонка rv не названа в ta_syn.py и ta_syn_rows.py; перехват read_parquet: чтений rv %d; series вызван %d раз, каждый раз с Y истины" % (len(honest["rv"]), len(honest["series"])))
    orig_inp, orig_ser = S.T.inputs, S.T.series

    muts = {"inputs(rv=True)": ("T", "inputs", lambda rv=None: orig_inp(True)),
            "Y := реальная RV в истине": ("S", "truth", lambda Z, M, C, X, kind, astar=S.ASTAR: (pd.read_parquet(S.T.RCK, columns=["rv"])["rv"].to_numpy(), np.ones(len(Z)))),
            "series на реальной RV": ("T", "series", lambda kind, rv, *a, **k: orig_ser(kind, pd.read_parquet(S.T.RCK, columns=["rv"])["rv"].to_numpy(), *a, **k))}
    for nm, (who, attr, f) in muts.items():
        with K.patched(S.T if who == "T" else S, attr, f):
            caught = bool(viol(trace(lambda: S.one(("speed", 1, 0)))))
        print("мутант TA-M8 «%s»: %s" % (nm, "пойман" if caught else "НЕ ПОЙМАН"))
        bad += [] if caught else ["мутант TA-M8 «%s» не пойман" % nm]
    return bad
