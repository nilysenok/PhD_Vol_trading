"""Проверки листа TA-SYN: Y.G1 (--check), Y.G4 (--check-truth); Y.G2 (--check-rules) и Y.G3 (--check-iso) — `ta_syn_chk2.py`. ТОЛЬКО ЧТЕНИЕ: sha256 входов, CSV, CHECKPOINT, ALL_TRIALS, выходов `TA/` до и после (TA-M10).
Проверяется боевой путь: пересчёт идёт через `ta_syn.run` / `ta_syn.admit` → `ta_core.series` (№ 182 в); мутации — подменой атрибутов модуля в памяти с возвратом в `finally` (№ 43)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import hashlib
import json
from contextlib import contextmanager

import numpy as np
import pandas as pd

from models_v2.s18 import iv_syn as IS
from models_v2.s18 import ta_syn as S
from models_v2.s18 import ta_syn_rows as RW

ROOT = S.ROOT
CKPT = ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
WATCH = [S.CSV, CKPT, ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", S.T.RCK, S.T.ACT, *S.T.X1S, S.T.W5G]


def _hashes() -> dict:
    ps = WATCH + sorted((ROOT / "data/regen/harj_struct/TA").glob("*")) + sorted((ROOT / "docs/otchety/harj_struct").glob("S_TA_*"))
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in ps if p.is_file()}


def run(fn, name: str) -> int:
    before = _hashes()
    bad = fn()
    after = _hashes()
    if after != before:
        bad.append("входы, CSV, CHECKPOINT или выходы изменились (sha256 до ≠ после)")
    print("sha256 входов, выходов, CSV, CHECKPOINT и реестра до и после равны: %s (%d файлов)" % (after == before, len(before)))
    for b in bad:
        print("ОШИБКА:", b)
    print("%s: %s" % (name, "ok" if not bad else "FAIL"))
    return 1 if bad else 0


@contextmanager
def patched(obj, attr, new):
    old = getattr(obj, attr)
    setattr(obj, attr, new)
    try:
        yield
    finally:
        setattr(obj, attr, old)


def check_syn() -> list:
    """Y.G1: пересчёт всего допуска (R = 200, сиды SeedSequence([20261114, 269, r])) побитно = CSV и ключу; admitted выведен из (а), (б), (в) кодом."""
    from models_v2.s18 import r_reg as RR
    bad, calls = [], []
    orig = S.run
    with patched(S, "run", lambda *a, **k: (calls.append(a[:2]), orig(*a, **k))[1]):
        a = S.admit()
    bad += [] if len(calls) >= 3 else ["admit не вызывает ta_syn.run (TA-M14)"]
    csv = pd.read_csv(S.CSV, dtype=str, keep_default_na=False)
    mine = pd.DataFrame([(k, S._num(v), st) for k, v, st in a["rows"]], columns=["key", "value", "status"])
    if not (list(csv["key"]) == list(mine["key"]) and list(csv["status"]) == list(mine["status"])):
        bad.append("ключи или статусы CSV ≠ пересчёту")
    diff = [k for k, x, y in zip(csv["key"], csv["value"], mine["value"]) if x != y]
    bad += ["значения CSV ≠ пересчёту побитно: %d строк, первая %s" % (len(diff), diff[0])] if diff else []
    cp = json.loads(CKPT.read_text(encoding="utf-8")).get(S.KEY)
    if cp is None:
        return bad + ["в CHECKPOINT нет ключа %s" % S.KEY]
    want = S.key_of(a, cp["written_at"])
    want["wall_sec"] = cp["wall_sec"]
    if RR._dump(want) != RR._dump(cp):
        bad.append("ключ %s ≠ пересчёту" % S.KEY)
    v = {k: float(x) for k, x in zip(csv["key"], csv["value"])}
    adm = RW.admission(v)
    if not (cp["admitted"] == adm["admitted"] == (adm["a"] and adm["b"] and adm["c"]) and (cp["a"], cp["b"], cp["c"]) == (adm["a"], adm["b"], adm["c"])):
        bad.append("admitted в ключе не выведен из частей (а), (б), (в) по CSV")
    if cp["csv_sha256"] != hashlib.sha256(S.CSV.read_bytes()).hexdigest():
        bad.append("csv_sha256 в ключе ≠ файлу")
    print("пересчёт R = %d: k = %d (k_bound %s); (а) %s (б) %s (в) %s; admitted = %s; %.0f с" % (S.REPS, a["plan"]["k"], a["plan"]["k_bound"], adm["a"], adm["b"], adm["c"], adm["admitted"], a["sec"]))
    print("(а)", adm["a_vals"], "(б)", adm["b_vals"], "(в)", adm["c_vals"])
    return bad


def truth_bad(ks=(1, 4), r: int = 0) -> list:
    """Y.G4: истина в классе (F с фиксированным α* на Y = F* побитно, e = 0), «нулевой»: g_1 = 0 точно; e(F) ≥ 0 у всех рядов; Z = `iv_syn.noise`."""
    bad, X = [], S.inp()
    z = IS.noise(np.random.default_rng(np.random.SeedSequence([20261114, 269, r])), 2198, "cal")
    bad += [] if np.array_equal(S.noise_of(r), z) else ["Z ≠ iv_syn.noise(default_rng(SeedSequence([20261114, 269, r])), 2198, 'cal')"]
    for k in ks:
        M, C = S.experts(X, k)
        for scen, kind in S.TRUTH.items():
            Y, Fs = S.truth(z, M, C, X, kind)
            F = S.fixed_F(Y, M, C, X, kind)
            if not np.array_equal(F, Fs) or S.e_of(Fs, F) != 0.0:
                bad.append("k=%d, %s: F с фиксированным α* на Y ≠ F* побитно (e = %.3g)" % (k, scen, S.e_of(Fs, F)))
        Y0, F0 = S.truth(z, M, C, X, "TA1")
        g1 = S.e_of(F0, S.fixed_F(Y0, M, C, X, "TA1"))
        bad += [] if g1 == 0.0 else ["k=%d, «нулевой»: g_1 = %.3g ≠ 0" % (k, g1)]
    o = S.one(("speed", 4, r))
    neg = {x: v for x, v in o["e"].items() if v < -1e-12}
    bad += ["e(F) < 0: %s" % neg] if neg else []
    bad += [] if o["e_star"] == 0.0 else ["e(F*) = %.3g ≠ 0" % o["e_star"]]
    return bad


def check_truth() -> list:
    bad = truth_bad()
    print("истина в классе: F с фиксированным α* на Y = F* побитно (k = 1, 4; «скорость», «нулевой», «средняя скорость»); g_1(«нулевой») = 0; e(F) ≥ 0; e(F*) = 0; Z = iv_syn.noise")
    fixed_sel = lambda Y, M, C, X, kind, astar=S.ASTAR: S.T.series(kind, Y, M, C, X)["F"]       # noqa: E731  TA-M17: выбранный α вместо α*
    muts = {"g с выбранным α вместо α*": ("fixed_F", fixed_sel), "e со знаком минус": ("e_of", lambda a, b, o=S.e_of: -o(a, b)),
            "e(F*) ≠ 0": ("e_of", lambda a, b, o=S.e_of: o(a, b) + 1e-3)}
    for nm, (attr, f) in muts.items():
        with patched(S, attr, f):
            caught = bool(truth_bad(ks=(1,)))
        print("мутант TA-M17 «%s»: %s" % (nm, "пойман" if caught else "НЕ ПОЙМАН"))
        bad += [] if caught else ["мутант TA-M17 «%s» не пойман" % nm]
    return bad


def check_rules() -> list:
    from models_v2.s18 import ta_syn_chk2 as C2
    return C2.check_rules()


def check_iso() -> list:
    from models_v2.s18 import ta_syn_chk2 as C2
    return C2.check_iso()
