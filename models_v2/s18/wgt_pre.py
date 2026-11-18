"""W13-GT, проверки до расчёта P1–P12 (карточка `docs/otchety/harj_struct/GT/CARD.md` разд. 9; гейты `GT/GATES.md`). Вызываются из `wgt_chk --pre [имя]`; только чтение.
Только синтетика: реальные d, t⁺, B, s, C_R, gap; цель Y — синтетическая; сигнал «g» на реальной RV не вызывается (реальная RV читается одной проверкой `nest` — ветка «dl», воспроизведение сохранённого `rck`).
Проверки: deriv (P1), issued (P2), pit (P3), nest (P4), eta (P5), known (P6), finite (P10), syn (P11), iso (P12). API: `CHECKS`, `run_pre(names)`, `snapshot`, `closure`."""
from __future__ import annotations

import ast
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from models_v2.s11.v4_ntp_state import qlike
from models_v2.s15 import de_e1_state as E1
from models_v2.s16 import x1_w3_core as W3
from models_v2.s16 import x1_w5_gap as W5
from models_v2.s18 import w1_guard as GU
from models_v2.s18 import w1_reg as REG
from models_v2.s18 import wgt_core as K
from models_v2.s18 import wgt_syn as S

ROOT = K.ROOT
OUTD = ROOT / "docs/otchety/harj_struct/GT"
SKIP = ("ADMIT.json", "ADMIT.lock")
P_DERIV, P_PIT, P_SYN, P_FIN = 93100, 93110, 93120, 93130
_C = {}


def inp() -> dict:
    if "i" not in _C:
        _C["i"] = K.inputs_syn()
    return _C["i"]


def sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot(outd: Path = OUTD, skip=SKIP) -> dict:
    fs = [REG.CKPT, REG.TRIALS, K.RCK, ROOT / "data/regen/harj_x1/W5/w5g.parquet"] + [ROOT / p for p in W3.SRC.values()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): sha(p) for p in fs}
    out["выход W13/GT существует"] = str((ROOT / "data/regen/harj_struct/W13/GT").exists())
    return out


def closure() -> dict:
    base = ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, ROOT): sha(f) for f in fs}
    out[os.path.relpath(K.RCK, ROOT)] = sha(K.RCK)
    return out


def _ctrl_pass(world="a", k=2, seed=P_SYN, signal="g") -> tuple:
    i = inp()
    m = S.make(world, i, k, seed)
    c = S.ctrl(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], i["gap"])
    o = K.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"], signal)
    return m, c, o


def k_deriv() -> list:
    rng, n = np.random.default_rng(P_DERIV), 2000
    B = np.exp(rng.normal(0, 0.3, n))
    C = B * np.exp(rng.normal(0, 0.2, n))
    pi, kap = rng.uniform(0.05, 0.95, n), np.where(rng.random(n) < 0.2, rng.uniform(0.05, 0.3, n), 0.0)
    on = kap > 0
    Z = np.exp(0.5 * rng.standard_normal(n) - 0.125) * np.where(rng.random(n) < 0.01, 30.0, 1.0)
    X, F = K.issue(B, C, pi, kap, on)
    Y = F * Z
    ell = lambda p: qlike(Y, K.issue(B, C, p, kap, on)[1])
    h, g = 1e-6, K.signal_g(Y, F, B, C)
    num = (ell(pi + h) - ell(pi - h)) / (2 * h)
    numl = (ell(expit(logit(pi) + h)) - ell(expit(logit(pi) - h))) / (2 * h)
    sc = np.max(np.abs(g))
    e1, e2 = float(np.max(np.abs(num - g)) / sc), float(np.max(np.abs(numl - pi * (1 - pi) * g)) / sc)
    nz = np.abs(g) > 1e-6
    down = int((ell(expit(logit(pi) - 1e-4 * g))[nz] < ell(pi)[nz]).sum())
    up_mut = int((ell(expit(logit(pi) + 1e-4 * g))[nz] > ell(pi)[nz]).sum())
    mult, nok = float(np.max(np.abs(num - g * pi * (1 - pi))) / sc), float(np.max(np.abs(num - K.signal_g(Y, X, B, C))) / sc)
    print("deriv: ∂ℓ/∂π против g max отн. %.2e; ∂ℓ/∂logit π против π(1−π)g %.2e; шаг −ηg уменьшил ℓ у %d из %d; мутанты: знак — ℓ растёт у %d, π(1−π) — %.2e, без κ в F_j — %.2e" % (e1, e2, down, int(nz.sum()), up_mut, mult, nok))
    ok = e1 <= 1e-6 and e2 <= 1e-6 and down == int(nz.sum()) and up_mut == int(nz.sum()) and mult > 1e-3 and nok > 1e-6
    return [] if ok else ["deriv: %.2e %.2e %d/%d мутанты %d %.2e %.2e" % (e1, e2, down, nz.sum(), up_mut, mult, nok)]


def k_issued() -> list:
    m, c, o = _ctrl_pass()
    i, bad = inp(), []
    closed = np.flatnonzero(i["tp"] <= i["d"][-1])
    g = K.signal_g(m["Y"], o["F_issued"], m["Bt"], m["Ct"])
    cur = K.signal_g(m["Y"], K.issue(m["Bt"], m["Ct"], o["pi"][-1], c["kappa"], c["on"])[1], m["Bt"], m["Ct"])
    same, mut = bool((o["g"][closed] == g[closed]).all()), float(np.max(np.abs(o["g"][closed] - cur[closed])))
    bad += [] if same else ["g ≠ сигнал по выпущенному F_j"]
    bad += [] if mut > 1e-6 else ["мутант «F_j пересчитан текущим π» не отличим"]
    try:
        K.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["d"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"])
        bad.append("пара с j ≥ i не отказана")
    except SystemExit as e:
        print("issued: пара j = i (t⁺ = d_j) отказана: %s" % str(e)[:60])
    print("issued: g по выпущенному F_j побитно %s; расхождение с пересчитанным по π последнего дня %.2e (мутант отличим)" % (same, mut))
    return bad


def _corrupt(m, c, i, D) -> tuple:
    late, after = i["tp"] > D, i["d"] > D
    return (np.where(late, m["Y"] * 7.0, m["Y"]), np.where(after, m["Bt"] * 1.7, m["Bt"]), np.where(after, m["Ct"] * 0.6, m["Ct"]), np.where(after, 1 - i["s"], i["s"]),
            np.where(after, c["kappa"] + 0.3, c["kappa"]), np.where(after, ~c["on"], c["on"]), np.where(after, c["eta"] * 3, c["eta"]), np.where(after, 0.05, c["a0"]), np.where(after, 0.05, c["a1"]))


def _early(tp, d):
    d, tp = np.asarray(d), np.asarray(tp)
    return d[np.clip(np.searchsorted(d, tp, side="left") - 1, 0, len(d) - 1)]


def k_pit() -> list:
    m, c, o0 = _ctrl_pass()
    i, bad = inp(), []
    closes = [p for p in range(1500, len(i["d"])) if i["d"][p] in set(i["tp"])]
    for p in (400, 1200, closes[0]):
        D = i["d"][p]
        args = _corrupt(m, c, i, D)
        o1 = K.pass_(args[0], args[1], args[2], args[3], i["d"], i["tp"], *args[4:])
        le = i["d"] <= D
        same = all((o0[k][le] == o1[k][le]).all() for k in ("pi", "pi0", "pi1", "X", "F")) and (o0["g"][i["tp"] <= D] == o1["g"][i["tp"] <= D]).all()
        orig, E1.closed_date = E1.closed_date, _early
        try:
            try:
                o2 = K.pass_(args[0], args[1], args[2], args[3], i["d"], i["tp"], *args[4:])
                o3 = K.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"])
                caught = not (o2["pi"][le] == o3["pi"][le]).all()
            except SystemExit:
                caught = True
        finally:
            E1.closed_date = orig
        print("pit %s (позиция %d): порча Y пар t⁺ > D и B, C, s, κ, η, α дней > D — π, π₀, π₁, X, F дней ≤ D и g пар t⁺ ≤ D побитно %s; мутант «закрыто + 1» пойман: %s" % (str(D)[:10], p, same, caught))
        bad += [] if same and caught else ["pit %s: честный %s, мутант пойман %s" % (str(D)[:10], same, caught)]
    return bad


def k_nest() -> list:
    r, bad = K.inputs_real(), []
    rk = r["rck"]
    c = E1.run(np.asarray(r["Y"]), r["B"], r["C"], r["s"], r["d"], r["tp"])
    o = K.pass_(r["Y"], r["B"], r["C"], r["s"], r["d"], r["tp"], r["kappa"], r["on"], c["eta"], c["a0"], c["a1"], "dl")
    for a, name in ((o["pi"], "pi"), (o["X"], "X1_R"), (o["F"], "F")):
        d = float(np.max(np.abs(a - rk[name].to_numpy())))
        print("nest: ветка dl, реальные данные: max |%s − rck.%s| = %.1e" % (name, name, d))
        bad += [] if d == 0.0 else ["nest %s: %.1e" % (name, d)]
    m, cs, ods = _ctrl_pass(signal="dl")
    same = (ods["pi"] == cs["pi"]).all() and (ods["X"] == cs["X1"]).all() and (ods["F"] == cs["F"]).all()
    i = inp()
    z = K.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], cs["kappa"], cs["on"], np.zeros(len(m["Y"])), cs["a0"], cs["a1"])
    dz = float(np.max(np.abs(z["pi"] - 0.5)))
    bad += [] if same and dz <= 1e-15 else ["nest синтетика: dl = E1.run %s; η ≡ 0 ⇒ π = ½: %.1e" % (same, dz)]
    print("nest: синтетика, dl = E1.run (π, X1, F) побитно %s; η ≡ 0 ⇒ max |π − ½| = %.1e" % (same, dz))
    try:
        K.pass_(r["Y"], r["B"], r["C"], r["s"], r["d"], r["tp"], r["kappa"], r["on"], c["eta"], c["a0"], c["a1"], "g")
        bad.append("сторож: g на реальной RV не отказан")
    except SystemExit:
        print("nest: сторож — g на реальной RV отказан")
    return bad


def k_eta() -> list:
    _, c, o = _ctrl_pass()
    ok = all(np.array_equal(o[k], c[k], equal_nan=True) for k in ("eta", "a0", "a1"))
    print("eta: η, α₀, α₁ цепочки GT = выход E1.run контроля побитно: %s" % ok)
    return [] if ok else ["eta/alpha ≠ контрольным"]


def k_known() -> list:
    d = np.array(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06"], "datetime64[ns]")
    tp, Y = np.append(d[1:], np.datetime64("2020-01-07", "ns")), np.array([1.2, 0.7, 2.0, 1.0])
    B, C, s, e, al = np.ones(4), np.full(4, np.e), np.array([0, 1, 0, 1]), 2.0, 0.1
    o = K.pass_(Y, B, C, s, d, tp, np.zeros(4), np.zeros(4, bool), np.full(4, e), np.full(4, al), np.full(4, al))
    F0 = np.exp(0.5)
    mix = lambda lg: float(logit((1 - al) * expit(lg) + al / 2))
    l0 = mix(-e * (1 - Y[0] / F0))
    F2 = np.exp(expit(l0))
    l1, l0b = mix(-e * (1 - Y[1] / F0)), mix(l0 - e * (1 - Y[2] / F2))
    want0, want1 = np.array([0.5, expit(l0), expit(l0), expit(l0b)]), np.array([0.5, 0.5, expit(l1), expit(l1)])
    err = max(float(np.max(np.abs(o["pi0"] - want0))), float(np.max(np.abs(o["pi1"] - want1))))
    only = o["pi0"][2] == o["pi0"][1] and o["pi1"][2] != o["pi1"][1] and o["pi0"][3] != o["pi0"][2] and o["pi1"][3] == o["pi1"][2]
    print("known: 3 пары, 2 цепочки, ручной расчёт — max |Δ| = %.1e; пара состояния 1 (день 2) цепочку 0 не меняет: %s" % (err, only))
    return [] if err <= 1e-15 and only else ["known: %.1e, only %s" % (err, only)]


def k_finite() -> list:
    bad = []
    for w in ("g_inj", "g_stress", "g_cal"):
        m, c, o = _ctrl_pass(w, 2, P_FIN)
        lg = logit(np.clip(np.column_stack([o["pi0"], o["pi1"]]), 1e-300, 1 - 1e-16))
        ok = np.isfinite(o["F"]).all() and (o["F"] > 0).all() and np.isfinite(lg).all() and o["pi"].min() >= 0.005 - 1e-12 and o["pi"].max() <= 0.995 + 1e-12
        print("finite: мир %s — F > 0 и конечен, π ∈ [0,005; 0,995], логиты конечны: %s (π %.4f…%.4f)" % (w, ok, o["pi"].min(), o["pi"].max()))
        bad += [] if ok else ["finite %s" % w]
    m, c, o = _ctrl_pass("a", 2, P_FIN)
    i, Y2 = inp(), m["Y"].copy()
    Y2[7] = np.nan
    try:
        K.pass_(Y2, m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"])
        bad.append("NaN во входе не отказан")
    except SystemExit as e:
        print("finite: NaN во входе — SystemExit: %s" % str(e)[:70])
    return bad


def k_syn() -> list:
    i, bad = inp(), []
    m = S.make("b", i, 2, P_SYN)
    g, c = m["online"], S.ctrl(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], i["gap"])
    bad += ["онлайн-контроль ≠ E1.run / walk: %s" % k for k in ("pi", "a0", "a1", "eta", "beta") if not np.array_equal(g[k], c[k], equal_nan=True)]
    w = W5.walk(i["d"], i["tp"], m["Y"], c["X1"], i["gap"])
    ok = (w["F"].to_numpy() == c["F"]).all() and (g["Fstar"] == c["F"]).all() and (np.where(c["on"], c["X1"] * np.exp(c["kappa"]), c["X1"]) == c["F"]).all()
    bad += [] if ok else ["κ^syn ≠ walk или F* ≠ F^ctrl"]
    D, Z2 = i["d"][1000], m["Z"].copy()
    Z2[i["d"] > D] *= 3.0
    g2 = S.gen_null_b(m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], i["gap"], Z2)
    le = i["d"] <= D
    fut = (g2["Fstar"][le] == g["Fstar"][le]).all() and (g2["Y"][le] == g["Y"][le]).all() and not (g2["Y"][~le] == g["Y"][~le]).all()
    bad += [] if fut else ["(б): порча Z дней > D изменила F^ctrl дней ≤ D"]
    ma = S.make("a", i, 2, P_SYN)
    ps = S.pi_star("a", i["s"])
    lnx = (1 - ps) * np.log(ma["Bt"]) + ps * np.log(ma["Ct"])
    e_tr = float(np.max(np.abs(ma["Fstar"] / np.exp(lnx + S.BETA_STAR * i["gap"]) - 1)))
    bad += [] if e_tr <= 1e-15 else ["истина (а) против независимой формулы %.2e" % e_tr]
    ca = S.ctrl(ma["Y"], ma["Bt"], ma["Ct"], i["s"], i["d"], i["tp"], i["gap"])
    e_or = float(np.max(np.abs(K.issue(ma["Bt"], ma["Ct"], ps, ca["kappa"], ca["on"])[1] / np.exp(lnx + ca["kappa"]) - 1)))
    bad += [] if e_or <= 1e-15 else ["F^or против независимой формулы %.2e" % e_or]
    bad += [] if (S.experts(i["B"], i["C"], 1)[1] == i["C"]).all() else ["k = 1: C̃ ≠ C"]
    seen, orig = [], pd.read_parquet
    pd.read_parquet = lambda p, *a, **kw: seen.append((str(p), kw.get("columns"))) or orig(p, *a, **kw)
    try:
        K.inputs_syn()
    finally:
        pd.read_parquet = orig
    leak = [t for t in seen if (t[1] is not None and "rv" in t[1]) or (t[1] is None and any(x in t[0] for x in ("rck", "x1", "k1", "k23")))]
    bad += [] if not leak and seen else ["inputs_syn читает rv: %s" % leak]
    print("syn: онлайн-контроль (б) = E1.run и walk побитно; F* = F^ctrl; порча Z дней > D F^ctrl ≤ D не меняет: %s; истина (а) %.1e, F^or %.1e; k = 1 ⇒ C̃ = C; чтений parquet %d, колонки rv нет: %s"
          % (fut, e_tr, e_or, len(seen), not leak))
    return bad


def _calls(tree, name):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and name in (getattr(n.func, "attr", None), getattr(n.func, "id", None))]


def k_iso() -> list:
    bad, base = [], ROOT / "models_v2/s18"
    trees = {m: ast.parse((base / ("wgt_%s.py" % m)).read_text(encoding="utf-8")) for m in ("core", "syn", "chk", "pre", "run")}
    comp = next((f for f in ast.walk(trees["run"]) if isinstance(f, ast.FunctionDef) and f.name == "compute"), None)
    body = [b for b in (comp.body if comp else []) if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))]
    first = bool(body) and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Call) and getattr(body[0].value.func, "attr", "") == "require"
    bad += [] if first else ["wgt_run.compute: первым действием не require"]
    bad += ["wgt_%s: вызов allow_real_g" % m for m in ("syn", "chk", "pre") if _calls(trees[m], "allow_real_g")]
    users = [f.name for m in ("chk", "pre", "syn") for f in ast.walk(trees[m]) if isinstance(f, ast.FunctionDef) and _calls(f, "inputs_real")]
    bad += [] if users == ["k_nest"] else ["inputs_real вызывается не только из k_nest: %s" % users]
    for m in ("chk", "run"):
        bad += [] if any(isinstance(n, ast.If) and "__main__" in ast.unparse(n.test) for n in trees[m].body) else ["wgt_%s: нет if __name__ == '__main__'" % m]
    before = snapshot()
    from models_v2.s18 import wgt_run as RUN
    try:
        RUN.check()
    except SystemExit:
        pass
    bad += [] if snapshot() == before else ["wgt_run.check изменил файлы"]
    sc = GU.team_scan("GT")
    print("iso: compute первым require %s; inputs_real только в k_nest %s; main-guard; wgt_run.check не пишет; team_scan(GT): нарушений %d" % (first, users == ["k_nest"], len(sc)))
    return bad + ["скан GT: %s" % x for x in sc]


def k_reg() -> list:
    import json
    from models_v2.s18 import w1_reg_w2 as RW2
    p = OUTD / "REG.json"
    if not p.exists():
        return ["нет REG.json"]
    m = json.loads(p.read_text(encoding="utf-8"))
    bad = [] if m.get("team") == "GT" and m.get("card_sha256") == sha(OUTD / "CARD.md") else ["REG.json: team ≠ GT или card_sha256 ≠ sha256 CARD.md"]
    try:
        rows, _, _, roles = RW2.rows_roles(m, sha(p), "GT")
        got = {r[0]: (roles.get(r[0]) if isinstance(roles.get(r[0]), str) else roles.get(r[0], {}).get("role", "main")) for r in rows}
        bad += [] if got == {"W13-GT1": "main"} else ["роли REG.json %s ≠ {W13-GT1: main}" % got]
        print("reg: строки %s; роли %s" % ([r[0] for r in rows], got))
    except SystemExit as e:
        bad.append("REG.json по правилам w1_reg_w2: %s" % e)
    return bad


CHECKS = dict(deriv=k_deriv, issued=k_issued, pit=k_pit, nest=k_nest, eta=k_eta, known=k_known, finite=k_finite, syn=k_syn, iso=k_iso, reg=k_reg)


def run_pre(names=None) -> dict:
    out = {}
    for k, f in CHECKS.items():
        if names and k not in names:
            continue
        t0 = time.time()
        out[k] = f()
        print("%s: %s (%.0f с)" % (k, "ok" if not out[k] else "FAIL " + "; ".join(out[k]), time.time() - t0), flush=True)
    return out
