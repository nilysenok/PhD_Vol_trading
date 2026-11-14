"""Проверки листа AL-TUNE (N.G1–N.G3). ТОЛЬКО ЧТЕНИЕ: sha256 `S_AL_TUNE.csv`, `CHECKPOINT.json`, `ALL_TRIALS.csv` и каталога `AL/` до и после (AL-M9).
Пересчёт боевым путём `al_tune.one` → `al_rule.walk2` (AL-M14): быстрый режим — r = 0, 1; `AL_SLOW=1` — все 16 повторов.
Запуск: `python3 -W ignore -m models_v2.s18.al_tune --check | --check-rules | --check-iso`."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import ast
import copy
import hashlib
import inspect
import json
import os
import math
from contextlib import contextmanager

import numpy as np
import pandas as pd

from models_v2.s18 import al_tune as T
from models_v2.s18 import al_world as AW
from models_v2.s18 import iv_syn as IS
from models_v2.s18 import r_walk as RW

ROOT = T.ROOT
CKPT = ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
WATCH = [T.CSV, CKPT, ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"]
AL_DIR = ROOT / "data/regen/harj_struct/AL"


def _hashes() -> dict:
    h = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in WATCH if p.exists()}
    if AL_DIR.exists():
        h.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(AL_DIR.rglob("*")) if p.is_file()})
    return h


def run(fn, name: str) -> int:
    before = _hashes()
    bad = fn()
    ok = _hashes() == before
    print("CSV, CHECKPOINT, ALL_TRIALS и AL/ до и после равны: %s" % ok)
    bad = bad + ([] if ok else ["выходы изменились (sha256 до ≠ после)"])
    for b in bad:
        print("ОШИБКА:", b)
    print("%s: %s" % (name, "ok" if not bad else "FAIL"))
    return 1 if bad else 0


def _load() -> tuple:
    df = pd.read_csv(T.CSV, dtype=str)
    rows = [(k, float(v), s) for k, v, s in df.itertuples(index=False)]
    return df, rows, json.loads(CKPT.read_text(encoding="utf-8"))[T.KEY]


def _synthetic(F: dict, b_mem: np.ndarray, b_int: np.ndarray) -> dict:
    """Построенные доли: e(AM) = 0, e(AMT, old) = 0, e(AMT, new) = g_s·b_r ⇒ share_new = b_r, share_old = 0."""
    G = copy.deepcopy(F)
    for (s, r), f in G.items():
        b = {"mem": b_mem, "int": b_int}.get(s, np.zeros(T.NREP))[r]
        for m in ("e", "efr", "q"):
            f["%s.AM.old" % m] = f["%s.AM.new" % m] = f["%s.AMT.old" % m] = 0.0
            f["%s.AMT.new" % m] = AW.GS.get(s, 0.0) * b
    return G


def _mut_rules() -> dict:
    return {"z=1,96": lambda sd: T.pick_R(sd, z=1.96), "порог 0,1": lambda sd: T.pick_R(sd, thr=0.1), "порог 0,05": lambda sd: T.pick_R(sd, thr=0.05),
            "R по прохождению (всегда 16)": lambda sd: (16, False), "R всегда 96": lambda sd: (96, False), "√R без корня": lambda sd: T.pick_R(sd * 1.0 / math.sqrt(2.0))}


def check_rules() -> list:
    df, rows, key = _load()
    bad, F = [], T.flat_of(rows)
    csv = {k: float(v) for k, v in zip(df["key"], df["value"])}
    if len(F) != 3 * T.NREP:
        return ["повторов в CSV %d ≠ %d" % (len(F), 3 * T.NREP)]
    der = T.derive(F)
    for k, v, _ in der:
        if csv[k] != v:
            bad.append("%s: CSV %r ≠ пересчёт %r" % (k, csv[k], v))
    v = dict((k, x) for k, x, _ in der)
    for a, b in (("n2.d_bar", "N2.d_bar"), ("n2.lo", "N2.lo"), ("n2.hi", "N2.hi"), ("n2.sd", "N2.sd"), ("sd_hat", "N3.sd_hat"), ("R", "N3.R")):
        ka = a.split(".")
        got = key[ka[0]][ka[1]] if len(ka) == 2 else key[a]
        if got != v[b]:
            bad.append("ключ %s %r ≠ %s %r" % (a, got, b, v[b]))
    if bool(key["n2"]["passed"]) != bool(v["N2.pass"]) or bool(key["flag_high_spread"]) != bool(v["N3.flag_high_spread"]):
        bad.append("ключ: флаги Н.2/Н.3 ≠ выведенным")
    if (T.pick_R(v["N3.sd_hat"])[0], T.T95, T.Z, T.THR, T.GRID) != (int(v["N3.R"]), 1.753, 1.645, 0.075, (16, 32, 64, 96)):
        bad.append("R, t, z, порог или сетка Н.3 ≠ объявленным")
    try:
        from scipy import stats
        if abs(stats.t.ppf(0.95, 15) - T.T95) > 5e-4:
            bad.append("t_{0,95; 15} ≠ 1,753")
    except ImportError:
        pass
    sds = (0.18, 0.19, 0.26, 0.37, 0.5)
    want = [(16, False), (32, False), (64, False), (96, False), (96, True)]
    if [T.pick_R(s) for s in sds] != want:
        bad.append("pick_R: известный ответ %s ≠ %s" % ([T.pick_R(s) for s in sds], want))
    base = np.arange(T.NREP) - 7.5
    unit = float(np.std(base, ddof=1))
    for sd_int, sd_mem, R, fl, who in ((0.2, 0.1, 32, False, "int"), (0.1, 0.5, 96, True, "mem")):
        G = _synthetic(F, base * sd_mem / unit, base * sd_int / unit)
        d = dict((k, x) for k, x, _ in T.derive(G))
        if abs(d["N3.sd_hat"] - max(sd_int, sd_mem)) > 1e-9 or int(d["N3.R"]) != R or bool(d["N3.flag_high_spread"]) != fl:
            bad.append("derive на построенных ŝd (%s): %r" % (who, (d["N3.sd_hat"], d["N3.R"], d["N3.flag_high_spread"])))
        if abs(d["N2.d_bar"] - float(np.mean(base * sd_mem / unit))) > 1e-9:
            bad.append("derive: d̄ на построенных долях")
    for name, f in _mut_rules().items():
        if all(f(s) == T.pick_R(s) for s in sds):
            bad.append("мутант Н.3 «%s» не пойман (AL-M19)" % name)
    src = inspect.getsource(T)
    if '"valid"' in src or "'valid'" in src:
        bad.append("al_tune ссылается на проверочный набор (AL-M5)")
    G0 = _synthetic(F, base * 0.0, base * 0.0)
    G1 = _synthetic(F, base * 0.0 + 0.1, base * 0.0 + 0.1)
    if not (dict((k, x) for k, x, _ in T.derive(G1))["N2.pass"] == 1.0 and dict((k, x) for k, x, _ in T.derive(G0))["N2.pass"] == 0.0):
        bad.append("Н.2: известный ответ (доля 0,1 ⇒ да; 0 ⇒ нет)")
    return bad


def check_all() -> list:
    df, rows, key = _load()
    bad = []
    if hashlib.sha256(T.CSV.read_bytes()).hexdigest() != key["csv_sha256"] or hashlib.sha256(T.SPEC.read_bytes()).hexdigest() != key["spec_sha256"]:
        bad.append("sha CSV или спецификации ≠ ключу")
    if not key["n1_ok"] or key["seeds"] != [20261114, 270, 1] or key["reps"] != T.NREP:
        bad.append("ключ: Н.1, сиды или число повторов")
    csv = dict(zip(df["key"], df["value"]))
    reps = range(T.NREP) if os.environ.get("AL_SLOW") == "1" else (0, 1)
    for s in T.SCENS:
        for r in reps:
            o = T.one((s, r))
            bad += o["bad"]
            for k, v, _ in T.rep_rows(o):
                if csv.get(k) != repr(float(v)):
                    bad.append("%s: CSV %s ≠ пересчёт %r" % (k, csv.get(k), v))
            print("пересчёт %s r=%d: %.0f с" % (s, r, o["wall"]), flush=True)
    bad += mutants_n1()
    bad += check_rules()
    return bad


def mutants_n1() -> list:
    """Н.1 ловит подложенное: правка новой вне ничьей, подмена λ* в ничьей, подмена G."""
    from models_v2.s18 import al_rule as AR
    bad, y = [], AW.y_of("mem", "tune", 0)
    res = AR.walk2(AW.ctx("AM", y))
    old, new = res["old"], res["new"]
    if T.n1_check(old, new)[0]:
        return ["чистый проход: Н.1 нарушено: %s" % T.n1_check(old, new)[0]]
    act = new["active"].to_numpy(bool) & ~new["tie"].to_numpy(bool)
    m = new.copy()
    th = RW.names("CK")[0]
    m.loc[np.flatnonzero(act)[5], th] += 1e-9
    if not T.n1_check(old, m)[0]:
        bad.append("мутант: правка θ новой вне ничьей не поймана")
    m = new.copy()
    m.loc[np.flatnonzero(act)[5], "C"] *= 1.000001
    if not T.n1_check(old, m)[0]:
        bad.append("мутант: правка C новой вне ничьей не поймана")
    ti = np.flatnonzero(new["tie"].to_numpy(bool) & new["active"].to_numpy(bool))
    m = new.copy()
    if len(ti):
        m.loc[ti[0], "lam"] = 0.5
        if not T.n1_check(old, m)[0]:
            bad.append("мутант: λ* в ничьей ≠ decide_ref не поймана")
    m = new.copy()
    m.loc[np.flatnonzero(act)[3], "G_1e-1_b3"] += 1e-6
    if not T.n1_check(old, m)[0]:
        bad.append("мутант: подмена G не поймана")
    return bad


@contextmanager
def _spy(seen: list):
    old = IS.noise

    def noise(rng, n, kind="cal"):
        bg = rng.bit_generator
        seen.append([int(v) for v in (getattr(bg, "seed_seq", None) or bg._seed_seq).entropy])
        return old(rng, n, kind)
    IS.noise = noise
    try:
        yield
    finally:
        IS.noise = old


def check_iso() -> list:
    bad, seen = [], []
    with _spy(seen):
        for s in T.SCENS:
            for r in range(T.NREP):
                AW.y_of(s, "tune", r)
        T.one(("int", 2))
    want = [[20261114, 270, 1, r] for r in range(T.NREP)]
    if any(x not in want for x in seen) or len(seen) != 3 * T.NREP + 1:
        bad.append("шпион iv_syn.noise увидел сиды вне [20261114, 270, 1, r<16]: %s" % [x for x in seen if x not in want][:3])
    tree = ast.parse(inspect.getsource(T))
    names = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)] + [n.id for n in ast.walk(tree) if isinstance(n, ast.Name)]
    if any(v in ("valid", "SEEDS") for v in names):
        bad.append("al_tune ссылается на набор valid или на словарь SEEDS (AL-M5)")
    leaked = [r for r in __import__("models_v2.s18.amd_guard", fromlist=["x"]).leaked()]
    if leaked:
        bad.append("READ_LOG с rv: %s" % leaked)
    spy2 = []
    with _spy(spy2):
        AW.z_of("valid", 0)
    if spy2 != [[20261114, 270, 2, 0]] or spy2[0] in want:
        bad.append("мутант: шпион не отличает проверочный набор")
    return bad
