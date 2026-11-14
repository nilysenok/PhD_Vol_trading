"""S-AC-EVAL/DOC, тестировщик: общие помощники (тестов нет). Синтетические ряды потерь с известными разностями, ключи CHECKPOINT для веток исхода, мутанты — копии исходника (`mutant`).
Ничего боевого не пишется и не читается: ни CHECKPOINT, ни `S_AC_*`, ни `data/regen/harj_struct/AC/` (идёт боевой допуск AC-SYN)."""
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import ac_eval_cfg as C

_N = itertools.count()
MULT = {"S-AC": 0.95, "S-ACT": 0.98, "S-ACO": 1.01, "S-ACP": 1.00, "S-RCK": 1.00}          # потери = L · множитель: Δ известны точно
NAMES = ("S-AC", "S-ACT", "S-ACP", "S-ACO", "S-RCK", "S-RCD", "X1", "W5-G", "K1", "K2", "K3", C.LVL)
N = 2198


def dates():
    return pd.bdate_range("2018-01-04", periods=N)


def synth_losses(seed=7) -> dict:
    r = np.random.default_rng(seed)
    L = np.exp(r.normal(0, 0.3, N))
    ls = {k: L * MULT[k] for k in MULT}
    for j, k in enumerate(("S-RCD", "X1", "W5-G", "K1", "K2", "K3", C.LVL)):                  # прочие базы — со своим шумом, чтобы p Холма не были нулевыми
        ls[k] = L * 0.95 * np.exp(r.normal(0.0015 * (j - 2), 0.25, N))
    return ls


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(c, k):
    Path(c).write_text(json.dumps(k, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def mutant(mod, tp, *pairs):
    src = Path(mod.__file__).read_text(encoding="utf-8")
    for old, new in pairs:
        assert src.count(old) == 1, "мутация не применилась: %r" % old
        src = src.replace(old, new)
    Path(tp).mkdir(parents=True, exist_ok=True)
    p = Path(tp) / ("mut%d.py" % next(_N))
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("ac_ev_mut_%d" % next(_N), p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


REG = dict(n=881, n_wide=3467, n_base=877, n_wide_base=3459)
SYN_TH = dict(share_min=0.25, null_min_pct=1.0)
SYN_A = dict(passed=False, **{"Y.mem.B.new.share_e.mean": 0.05, "Y.mem.B.new.share_e.lo": -0.02, "Y.mem.B.new.share_e.hi": 0.11, "Y.mem.B.new.d_AM_AMP_e.mean": 1e-5, "Y.mem.B.new.d_AM_AMP_e.hi": 2e-5})
SYN_A1 = dict(passed=False, **{"Y.int.B.new.share_e.mean": 0.04, "Y.int.B.new.share_e.lo": -0.03, "Y.int.B.new.share_e.hi": 0.1})
SYN_V = dict(passed=False, **{"Y.null.B.dq_new_AM_AMT_pct": 0.3, "Y.null.B.dq_new_AMP_AMT_pct": 0.2})


def syn_csv(rep, lo_mem, lo_int):
    """`S_AC_SYN.csv` (уровень А): key,value; возвращает sha256 для ключа."""
    rep = Path(rep)
    rep.mkdir(parents=True, exist_ok=True)
    rows = {"Y.mem.A.new.share_e.mean": 0.5, "Y.mem.A.new.share_e.lo": lo_mem, "Y.int.A.new.share_e.mean": 0.4, "Y.int.A.new.share_e.lo": lo_int,
            "Y.rob.B.new.share_e.mean": 0.03, "Y.rob.B.new.share_e.lo": -0.02, "Y.rob.B.new.share_e.hi": 0.08, "Y.rob.B.new.crit_a1_lo_ge_share_min": 0.0}
    pd.DataFrame(dict(key=list(rows), value=list(rows.values()))).to_csv(rep / "S_AC_SYN.csv", index=False)
    return sha(rep / "S_AC_SYN.csv")


def checkpoint(tp, branch, lo_mem=0.3, lo_int=0.3, n_ok=True):
    """Ключи: ветка 0p — verdict AC-DEC-0п (N не вырос); 0d — admitted False (N не вырос); ok — admitted True, N + 4 / + 8."""
    tp = Path(tp)
    tp.mkdir(parents=True, exist_ok=True)
    rep, c = tp / "rep", tp / "CHECKPOINT.json"
    reg = dict(REG)
    if branch in ("0p", "0d"):
        reg.update(n=877, n_wide=3459)
    k = {C.REG: reg, "S.TA.registered": dict(n=900, n_wide=3500), "x": 1}
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "S_AC_OR.csv").write_text("key,value\nx,1\n", encoding="utf-8")
    k[C.OR] = dict(verdict="AC-DEC-0п" if branch == "0p" else "годен", g_full=dict(mem=0.0001234, rob=0.0003, **{"int": 0.0002}), g_full_lo90=dict(mem=0.0001, rob=0.0001, **{"int": 0.00015}), g_A=dict(mem=0.0002, rob=0.0002, **{"int": 0.0001}),
                   o2=dict(mem=True, rob=True, **{"int": False}), reps=16, csv_sha256=sha(rep / "S_AC_OR.csv"))
    if branch != "0p":
        ok = branch == "ok"                                                                   # admitted = (а) ∧ (а′) ∧ (в): при допуске части пройдены
        a = dict(SYN_A, passed=ok, **({"Y.mem.B.new.share_e.lo": 0.3, "Y.mem.B.new.d_AM_AMP_e.hi": -1e-6} if ok else {}))                    # части допуска согласованы с числами ключа (правила разд. 5.8)
        a1 = dict(SYN_A1, passed=ok, **({"Y.int.B.new.share_e.lo": 0.3} if ok else {}))
        v = dict(SYN_V, passed=ok, **({"Y.null.B.dq_new_AM_AMT_pct": 1.5, "Y.null.B.dq_new_AMP_AMT_pct": 1.2} if ok else {}))
        k[C.SYN] = dict(admitted=ok, csv_sha256=syn_csv(rep, lo_mem, lo_int), thresholds=SYN_TH, a=a, a1=a1, v=v, R=64)
    k[C.REG].update(rows=4, registered_at="14.11.2026 18:00:00")
    (tp / "ALL_TRIALS.csv").write_text("id,name,formula,params,status,registered_at\n" + "".join("%s,имя,ф,п,%s,14.11.2026 18:00:00\n" % (i, "кандидат на проверку" if branch == "ok" else "не запускалось: допуск не пройден (Ж-271)") for i in ("S-AC", "S-ACT", "S-ACP", "S-ACO")), encoding="utf-8")
    dump(c, k)
    return c, rep
