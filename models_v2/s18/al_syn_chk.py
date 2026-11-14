"""Проверки листа AL-SYN (Y.G1–Y.G4). ТОЛЬКО ЧТЕНИЕ: sha256 `S_AL_SYN.csv`, `S_AL_TUNE.csv`, `CHECKPOINT.json`, `ALL_TRIALS.csv` и каталога `AL/` до и после (AL-M9).
Пересчёт боевым путём `al_syn.one` → `al_syn.walk_kind` → `al_rule.walk2` (AL-M14): быстрый режим — r = 0; `AL_SLOW=1` — все R повторов.
Запуск: `python3 -W ignore -m models_v2.s18.al_syn --check-pre | --check | --check-iso | --check-report`."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import ast
import hashlib
import inspect
import json
import math
import os

import numpy as np
import pandas as pd

from models_v2.s18 import al_rule as AR
from models_v2.s18 import al_syn as S
from models_v2.s18 import al_tune as T
from models_v2.s18 import al_tune_chk as TC
from models_v2.s18 import al_world as AW
from models_v2.s18 import iv_syn as IS

ROOT = S.ROOT
WATCH = [S.CSV, T.CSV, S.CKPT, ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"]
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
    df = pd.read_csv(S.CSV, dtype=str)
    return df, [(k, float(v), s) for k, v, s in df.itertuples(index=False)], json.loads(S.CKPT.read_text(encoding="utf-8"))[S.KEY]


# ---------- Y.G1 ----------

def seed_problems(valid: list, others: list) -> list:
    hit = sum(np.array_equal(v, o) for v in valid for o in others)
    hit0 = sum(round(float(v[0]), 15) in {round(float(o[0]), 15) for o in others} for v in valid)
    return [] if hit == 0 and hit0 == 0 else ["проверочный Z совпал с другим набором: %d / %d" % (hit, hit0)]


def _zs(R: int) -> tuple:
    z = lambda ent: IS.noise(np.random.default_rng(np.random.SeedSequence(list(ent))), AW.N, "cal")
    others = [z([*AW.SEEDS["tune"], r]) for r in range(R)] + [z([20261113, 268, r]) for r in range(R)] + [z([20261114, 269, r]) for r in range(R)]
    others += [z([20261114, 269, 998])] + [IS.noise(np.random.default_rng(9000 + r), AW.N, "cal") for r in range(R)] + [z([20261113, r]) for r in range(R)]
    return [AW.z_of("valid", r) for r in range(R)], others, [z([*AW.SEEDS["tune"], r]) for r in range(R)], [z([20261113, 268, r]) for r in range(R)]


def check_pre() -> list:
    cp0 = json.loads(S.CKPT.read_text(encoding="utf-8"))      # независимо от выходов AL-SYN (CSV и ключа S.AL.SYN может не быть)
    R, bad = int((cp0.get(S.KEY) or cp0[S.TUNE_KEY])["R"]), []      # если ключ S.AL.SYN уже записан — его R сверяется с S.AL.TUNE.R
    valid, others, tune, s268 = _zs(R)
    bad += seed_problems(valid, others)
    for name, mut in (("AL-M4: проверочный = настроечному", tune), ("AL-M4: проверочный = серии 268", s268)):
        if not seed_problems(mut, others):
            bad.append("мутант %s не пойман" % name)
    if list(S.SEED) != [20261114, 270, 2] or AW.SEEDS["valid"] != S.SEED:
        bad.append("сиды проверочного набора ≠ [20261114, 270, 2]")
    cp = json.loads(S.CKPT.read_text(encoding="utf-8"))
    tk = cp[S.TUNE_KEY]
    if S.pre(R, cp) or R != tk["R"] or not (tk["n1_ok"] and tk["n2"]["passed"]):
        bad.append("предпосылки 5.8 не выполнены: %s" % S.pre(R, cp))
    mut20 = {"нет S.AL.TUNE": ({k: v for k, v in cp.items() if k != S.TUNE_KEY}, R), "Н.1 не пройдена": ({**cp, S.TUNE_KEY: {**tk, "n1_ok": False}}, R),
             "Н.2 не пройдена": ({**cp, S.TUNE_KEY: {**tk, "n2": {**tk["n2"], "passed": False}}}, R), "R ≠ S.AL.TUNE.R": (cp, R + 1)}
    bad += ["мутант AL-M20 «%s» не пойман" % k for k, (c, r) in mut20.items() if not S.pre(r, c)]
    try:                                    # боевой путь: run(R ≠ S.AL.TUNE.R) отказывает до любого счёта
        S.run(R + 1)
        bad.append("AL-M20: run(R + 1) не отказал")
    except SystemExit:
        pass
    return bad


# ---------- Y.G2 ----------

def _synth_F(R: int, b_mem: float, b_int: float, q: dict) -> dict:
    """Построенные доли: e(AM) = 0, e(AMT, new) = g_s·b ⇒ share_e,new = b, share_old = 0; Q задаются."""
    F = {}
    for s in S.SCENS:
        for r in range(R):
            f = {"tf.AM": 0.5, "chg.AM": 0.5, "gam_c.AM": 0.5, "gam_p.AM": 0.5, "lam_0.1.AM": 0.5}
            for m, _, _ in S.MEAS:
                for k in ("AM", "AMT", "AMP"):
                    for p in S.PROCS:
                        f["%s.%s.%s" % (m, k, p)] = q[k] if m.startswith("q") else 0.0
                if not m.startswith("q"):
                    f["%s.AMT.new" % m] = AW.GS.get(s, 0.0) * {"mem": b_mem, "int": b_int}.get(s, 0.0)
            f["e.AMP.new"] = 0.5 * AW.GS.get(s, 0.0) * b_mem
            F[(s, r)] = f
    return F


def check_verdict() -> list:
    bad, v = [], S.verdict
    cases = [((0.10, -1e-9, 0.10, -0.15, -0.15), True), ((0.0999, -1e-9, 0.10, 0.0, 0.0), False), ((0.2, 0.0, 0.2, 0.0, 0.0), False), ((0.2, -1e-3, 0.0999, 0.0, 0.0), False),
             ((0.2, -1e-3, 0.2, -0.1501, 0.0), False), ((0.2, -1e-3, 0.2, 0.0, -0.1501), False), ((0.2, -1e-3, 0.2, -0.15, -0.15), True)]
    bad += ["verdict %r: %r ≠ %r" % (a, v(*a)["admitted"], w) for a, w in cases if v(*a)["admitted"] != w]
    for name, kw in (("порог доли 0,05", dict(share_min=0.05)), ("порог доли 0,15", dict(share_min=0.15)), ("нулевой порог −0,30", dict(null_min=-0.30)), ("нулевой порог −0,10", dict(null_min=-0.10))):
        if all(v(*a, **kw)["admitted"] == w for a, w in cases):
            bad.append("мутант порога «%s» не пойман (AL-M5)" % name)
    if (S.SHARE_MIN, S.NULL_MIN) != (0.10, -0.15) or S.QOR != 0.23263315913819718:
        bad.append("пороги или Q_or ≠ объявленным")
    return bad


def check_measure() -> list:
    """Мера e (5.4): известный ответ; мутанты AL-M17 — против Y, против F* другого сценария, на F_fr вместо F."""
    n, bad = AW.N, []
    fs, y = np.full(n, 2.0), np.full(n, 3.7)
    ln = np.log(fs * math.exp(0.1))
    df = pd.DataFrame(dict(active=np.ones(n, bool), F=np.exp(ln), F_fr=np.exp(ln + 0.3)))
    got = S.metrics("mem", y, {"old": df, "new": df}, fs)
    want_e, want_efr = math.exp(-0.1) + 0.1 - 1, math.exp(-0.4) + 0.4 - 1
    if abs(got["e.new"] - want_e) > 1e-12 or abs(got["efr.new"] - want_efr) > 1e-12 or abs(got["q.new"] - (3.7 / (2 * math.exp(0.1)) + math.log(2 * math.exp(0.1)) - math.log(3.7) - 1)) > 1e-12:
        bad.append("метрики: известный ответ %r" % got)
    for name, m in (("против Y", S.metrics("mem", y, {"old": df, "new": df}, y)), ("F* другого сценария", S.metrics("mem", y, {"old": df, "new": df}, fs * 1.5)),
                    ("на F_fr", dict(got, **{"e.new": got["efr.new"]}))):
        if abs(m["e.new"] - want_e) <= 1e-9:
            bad.append("мутант AL-M17 «%s» не пойман" % name)
    if len({float(np.round(AW.lnF_star(s).mean(), 9)) for s in ("mem", "int", "null")}) != 3:
        bad.append("F* трёх сценариев не различаются")
    return bad


def check_derive(df: pd.DataFrame, rows: list, key: dict) -> list:
    bad, R = [], int(key["R"])
    F = T.flat_of(rows)
    if len(F) != 4 * R:
        return ["повторов в CSV %d ≠ %d" % (len(F), 4 * R)]
    csv = dict(zip(df["key"], df["value"]))
    der = S.derive(F, R)
    bad += ["%s: CSV %s ≠ пересчёт %r" % (k, csv.get(k), v) for k, v, _ in der if csv.get(k) != repr(float(v))]
    d = {k: v for k, v, _ in der}
    vd = S.verdict(d["Y.mem.new.share_e.lo"], d["Y.mem.new.d_AM_AMP_e.hi"], d["Y.int.new.share_e.lo"], d["Y.null.dq_new_AM_ALT_pct"], d["Y.null.dq_new_AMP_ALT_pct"])
    if (key["a"]["passed"], key["a1"]["passed"], key["v"]["passed"], key["admitted"]) != (vd["a"], vd["ap"], vd["v"], vd["admitted"]) or bool(d["Y.admitted"]) != vd["admitted"]:
        bad.append("ключ: части допуска или admitted ≠ выведенному кодом")
    for a, k in (("a", "Y.mem.new.share_e.lo"), ("a", "Y.mem.new.d_AM_AMP_e.hi"), ("a1", "Y.int.new.share_e.lo"), ("v", "Y.null.dq_new_AM_ALT_pct"), ("v", "Y.null.dq_new_AMP_ALT_pct")):
        if key[a][k] != d[k]:
            bad.append("ключ %s.%s ≠ пересчёт" % (a, k))
    q = {"AM": 1.0, "AMT": 1.0, "AMP": 1.0}
    dd = {k: v for k, v, _ in S.derive(_synth_F(8, 0.3, 0.2, q), 8)}
    if abs(dd["Y.mem.new.share_e.mean"] - 0.3) > 1e-9 or abs(dd["Y.int.new.share_e.mean"] - 0.2) > 1e-9 or abs(dd["Y.mem.old.share_e.mean"]) > 1e-12 or dd["Y.mem.new.d_AM_AMP_e.mean"] >= 0:
        bad.append("derive на построенных долях: %r" % [dd[k] for k in ("Y.mem.new.share_e.mean", "Y.int.new.share_e.mean", "Y.mem.old.share_e.mean")])
    return bad


def _count_walks(fn, *a) -> int:
    cnt, orig = [0], AR.walk2

    def spy(*x, **k):
        cnt[0] += 1
        return orig(*x, **k)
    AR.walk2 = spy
    try:
        fn(*a)
    finally:
        AR.walk2 = orig
    return cnt[0]


def check_all() -> list:
    df, rows, key = _load()
    bad = []
    if hashlib.sha256(S.CSV.read_bytes()).hexdigest() != key["csv_sha256"] or hashlib.sha256(S.SPEC.read_bytes()).hexdigest() != key["spec_sha256"]:
        bad.append("sha CSV или спецификации ≠ ключу")
    if list(key["seeds"]) != [20261114, 270, 2] or json.loads(S.CKPT.read_text(encoding="utf-8"))[S.TUNE_KEY]["R"] != key["R"]:
        bad.append("ключ: сиды или R ≠ S.AL.TUNE.R")
    bad += check_derive(df, rows, key) + check_verdict() + check_measure()
    csv = dict(zip(df["key"], df["value"]))
    reps = range(int(key["R"])) if os.environ.get("AL_SLOW") == "1" else (0,)
    for r in reps:
        for s in S.SCENS:
            o_ = []
            n = _count_walks(lambda: o_.append(S.one((s, r))))
            o = o_[0]
            if n != len(S.KINDS[s]):
                bad.append("AL-M14: %s r=%d — walk2 вызван %d раз вместо %d" % (s, r, n, len(S.KINDS[s])))
            bad += o["bad"] + ["%s: CSV %s ≠ пересчёт %r" % (k, csv.get(k), v) for k, v, _ in S.rep_rows(o) if csv.get(k) != repr(float(v))]
            print("пересчёт %s r=%d: %.0f с" % (s, r, o["wall"]), flush=True)
    if _count_walks(lambda: None) != 0 or _count_walks(lambda: S.walk_kind("AM", np.ones(AW.N))) != 1:
        bad.append("AL-M14: счётчик walk2 или walk_kind мимо al_rule.walk2")
    if _count_walks(lambda: AR.RW.month_bounds) != 0 or "AR.walk2" not in inspect.getsource(S.walk_kind):
        bad.append("AL-M14: walk_kind не вызывает al_rule.walk2")
    if "pick_R" in inspect.getsource(S) or "TUNE_KEY" not in inspect.getsource(S.write):
        bad.append("AL-M5: R выбирается в al_syn или не берётся из S.AL.TUNE")
    return bad


# ---------- Y.G3 ----------

FORBID = {"am_walk": {"ctx"}, "x1_w3_core": {"load"}, "cm_layers": {"inputs"}}


def bad_refs(src: str) -> list:
    """AST: обращения к `am_walk.ctx`, `x1_w3_core.load`, `cm_layers.inputs` (по псевдонимам и `from … import`)."""
    tree, alias, out = ast.parse(src), {}, []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            alias.update({(a.asname or a.name).split(".")[-1]: a.name.split(".")[-1] for a in n.names})
        if isinstance(n, ast.ImportFrom):
            for a in n.names:
                if a.name in FORBID:                    # from models_v2.s18 import am_walk [as W]
                    alias[a.asname or a.name] = a.name
                if a.name in FORBID.get(n.module.split(".")[-1], ()):     # from …am_walk import ctx
                    out.append("импорт %s.%s" % (n.module, a.name))
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.attr in FORBID.get(alias.get(n.value.id, ""), ()):
            out.append("%s.%s" % (alias[n.value.id], n.attr))
    return out


def check_iso() -> list:
    from models_v2.s18 import amd_guard
    bad, seen = [], []
    with TC._spy(seen):
        S.one(("null", 1))
        AW.y_of("int", "valid", 2)
    want = {(20261114, 270, 2, r) for r in range(64)}
    if not seen or any(tuple(x) not in want for x in seen):
        bad.append("шпион iv_syn.noise увидел сиды вне [20261114, 270, 2, r]: %s" % [x for x in seen if tuple(x) not in want][:3])
    if amd_guard.leaked():
        bad.append("READ_LOG с rv: %s" % amd_guard.leaked())
    import models_v2.s18.al_tune as t_
    import models_v2.s18.al_world as w_
    for m in (S, t_, w_):
        bad += ["%s: %s" % (m.__name__, x) for x in bad_refs(inspect.getsource(m))]
    mut = {"am_walk.ctx": "from models_v2.s18 import am_walk as W\nx = W.ctx('AM')", "cm_layers.inputs": "from models_v2.s18 import cm_layers\ncm_layers.inputs()",
           "x1_w3_core.load": "from models_v2.s18 import x1_w3_core as X\nX.load()", "from-import": "from models_v2.s18.am_walk import ctx\nctx('AM')"}
    bad += ["мутант AL-M7 «%s» не пойман" % k for k, src in mut.items() if not bad_refs(src)]
    src = inspect.getsource(S).split("\n")
    if "G.install()" not in "\n".join(src[:25]) or "amd_guard" not in "\n".join(src[:25]):
        bad.append("сторож amd_guard не первой строкой входа")
    c = AW.ctx("AM", np.full(AW.N, 2.0))
    if not np.all(c.x["rv"].to_numpy(float) == 2.0):
        bad.append("AL-M7: rv окна не заменён на Y до слоёв")
    return bad


# ---------- Y.G4 ----------

def check_report() -> list:
    df, rows, key = _load()
    ks, bad = set(df["key"]), []
    need = ["Y.mem.new.share_e.sd", "Y.mem.new.share_e.hw", "Y.int.new.share_e.hw", "Y.mem.new.d_AM_AMP_e.hw", "Y.weak.new.share_e.mean", "Y.weak.new.d_AM_AMT_e.hw", "Y.mem.new_minus_old.share_e.mean",
            "Y.null.cost_e_new_minus_old.AM", "Y.null.cost_pct_Qor.AMT", "Y.mem.tf.AM", "Y.mem.gam_c.AM", "Y.mem.new.share_q.mean", "Y.mem.new.share_qfr.mean", "Y.mem.new.share_efr.mean"]
    bad += ["нет строки CSV %s" % k for k in need if k not in ks]
    if "wall_sec" not in key or not key["wall_sec"] > 0:
        bad.append("ключ без wall_sec")
    d = dict(zip(df["key"], map(float, df["value"])))
    tune = json.loads(S.CKPT.read_text(encoding="utf-8"))[S.TUNE_KEY]
    if not (d.get("Y.mem.new.share_e.hw", 9.0) <= 0.075 or tune["flag_high_spread"]):
        print("ПРЕДУПРЕЖДЕНИЕ: полуширина share_e (а) %.4f > 0,075 без флага Н.3 — раскрыто, разброс выше расчётного" % d["Y.mem.new.share_e.hw"])
        bad.append("полуширина share_e (а) %.4f > 0,075 и нет флага «разброс выше расчётного» из Н.3" % d["Y.mem.new.share_e.hw"])
    return bad
