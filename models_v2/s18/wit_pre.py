"""W14-IT, проверки до допуска (карточка `docs/otchety/harj_struct/IT/CARD.md` разд. 7; гейты `IT/GATES.md` P1–P12). Вызываются из `wit_chk --pre [имя]`; только чтение.
Только синтетика: реальные d, t⁺, B, s, C_R, gap; цель Y — синтетическая; реальная RV читается одной проверкой `nest` — ветка «dl» (воспроизведение сохранённого `rck`).
Проверки: deriv (P1), solver (P2), beqc (P3), overshoot (P4), pit (P5), nest (P6), eta (P7), qpi (P8), finite (P9), syn (P10), iso (P11), reg (P12). API: `CHECKS`, `run_pre(names)`, `snapshot`, `closure`, `inp`, `sha`.
Seeds разработки: 94100 (deriv), 94101 (solver, b = c), 94110 (pit, nest), 94120 (syn), 94130 (finite), 94102 (qpi, проход)."""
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

from models_v2.s15 import de_e1_state as E1
from models_v2.s16 import x1_w3_core as W3
from models_v2.s18 import w1_guard as GU
from models_v2.s18 import w1_reg as REG
from models_v2.s18 import wgt_core as K
from models_v2.s18 import wgt_syn as GS
from models_v2.s18 import wit_core as T
from models_v2.s18 import wit_syn as S

ROOT = K.ROOT
OUTD, GTD = ROOT / "docs/otchety/harj_struct/IT", ROOT / "docs/otchety/harj_struct/GT"
SKIP = ("ADMIT.json", "ADMIT.lock")
P_DERIV, P_SOLV, P_QPI, P_PIT, P_SYN, P_FIN = 94100, 94101, 94102, 94110, 94120, 94130
_C = {}


def inp() -> dict:
    if "i" not in _C:
        _C["i"] = K.inputs_syn()
    return _C["i"]


def sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def snapshot(outd: Path = OUTD, skip=SKIP) -> dict:
    """Охраняемые файлы: реестр, ряды, исходные таблицы, IT (кроме ADMIT.*), GT/*, wgt_*.py, выходы W13/W14; сравнивается по объединению ключей до и после."""
    fs = [REG.CKPT, REG.TRIALS, K.RCK, ROOT / "data/regen/harj_x1/W5/w5g.parquet"] + [ROOT / p for p in W3.SRC.values()]
    fs += [p for p in sorted(outd.glob("*")) if p.is_file() and p.name not in skip] + [p for p in sorted(GTD.glob("*")) if p.is_file()] + sorted((ROOT / "models_v2/s18").glob("wgt_*.py"))
    out = {str(p): sha(p) for p in fs}
    out["выход W13/GT существует"] = str((ROOT / "data/regen/harj_struct/W13/GT").exists())
    out["выход W14/IT существует"] = str((ROOT / "data/regen/harj_struct/W14/IT").exists())
    return out


def closure() -> dict:
    base = ROOT / "models_v2"
    fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None) and os.path.realpath(m.__file__).startswith(str(base))})
    out = {os.path.relpath(f, ROOT): sha(f) for f in fs}
    out[os.path.relpath(K.RCK, ROOT)] = sha(K.RCK)
    return out


def _pass(world="a", k=2, seed=P_SYN, step="it"):
    i = inp()
    m = GS.make(world, i, k, seed)
    c = GS.ctrl(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], i["gap"])
    return m, c, T.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"], step)


def _cases(rng, n, wide: bool = True) -> tuple:
    """Случайные входы: wide — с выбросами Y/F до e^±9 и крупными c (решатель); иначе мягкие (производные: центральные разности)."""
    lnB, c = rng.normal(0, 0.3, n), rng.normal(0, 0.4, n) * np.where(rng.random(n) < 0.05, 5.0, 1.0) * (1.0 if wide else 0.5)
    kap = np.where(rng.random(n) < 0.2, rng.uniform(-0.3, 0.3, n), 0.0)
    uq, eta = logit(rng.uniform(0.005, 0.995, n)), rng.uniform(0.1, 30.0, n)
    lnY = lnB + rng.uniform(0, 1, n) * c + kap + rng.normal(0, 1.2 if wide else 0.5, n) + (np.where(rng.random(n) < 0.02, rng.choice([-9.0, 9.0], n), 0.0) if wide else np.where(rng.random(n) < 0.01, np.log(30.0), 0.0))
    return uq, lnY, lnB, lnB + c, kap, eta


def _ref(uq, lnY, lnB, lnC, kap, eta) -> tuple:
    """Независимые эталоны (векторно): бисекция по J'(p) в координате p и чистая бисекция по h(u) на широкой скобке (разд. 7 P2)."""
    G = np.abs(lnC - lnB) * (1.0 + np.maximum(T.ratio(0.0, lnY, lnB, lnC, kap), T.ratio(1.0, lnY, lnB, lnC, kap)))
    lo, hi = uq - eta * G - 1.0, uq + eta * G + 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        pos = T.h_of_u(mid, uq, lnY, lnB, lnC, kap, eta) > 0
        hi, lo = np.where(pos, mid, hi), np.where(pos, lo, mid)
    u_ref, q = 0.5 * (lo + hi), expit(uq)
    pl, ph = np.full(len(uq), 1e-300), np.full(len(uq), 1.0 - 1e-16)
    for _ in range(100):
        mid = 0.5 * (pl + ph)
        pos = T.dJ(mid, q, eta, lnY, lnB, lnC, kap) > 0
        ph, pl = np.where(pos, mid, ph), np.where(pos, pl, mid)
    return 0.5 * (pl + ph), u_ref


def _solve(uq, lnY, lnB, lnC, kap, eta) -> tuple:
    out = [T.prox_step(uq[t], lnY[t], lnB[t], lnC[t], kap[t], eta[t]) for t in range(len(uq))]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.array([o[2] for o in out])


def k_deriv() -> list:
    rng, n, h1, h2 = np.random.default_rng(P_DERIV), 4000, 1e-6, 1e-4
    uq, lnY, lnB, lnC, kap, eta = _cases(rng, n, wide=False)
    p, q, a = rng.uniform(0.02, 0.98, n), expit(uq), (lnY, lnB, lnC, kap)
    ok_all, msg = True, []
    for nm, f, f1, f2 in (("L", lambda x: T.L(x, *a), T.dL(p, *a), T.d2L(p, *a)), ("KL", lambda x: T.KL(x, q), T.dKL(p, q), T.d2KL(p)), ("J", lambda x: T.J(x, q, eta, *a), T.dJ(p, q, eta, *a), T.d2J(p, q, eta, *a))):
        e1 = float(np.max(np.abs((f(p + h1) - f(p - h1)) / (2 * h1) - f1) / np.maximum(1.0, np.abs(f1))))
        e2 = float(np.max(np.abs((f(p + h2) - 2 * f(p) + f(p - h2)) / h2 ** 2 - f2) / np.maximum(1.0, np.abs(f2))))
        ok_all &= e1 <= 1e-6 and e2 <= 1e-4
        msg.append("%s' %.1e, %s'' %.1e" % (nm, e1, nm, e2))
    j2, hu = T.d2J(p, q, eta, *a), T.h_of_u(logit(p), uq, *a[:3], kap, eta)
    eh = float(np.max(np.abs(hu - T.dJ(p, q, eta, *a)) / np.maximum(1.0, np.abs(hu))))
    print("deriv: отн. ошибки (центр. разность 1e-6; вторая разность 1e-4): %s; min J'' = %.3f > 0; h(u) = J'(expit u): %.1e" % ("; ".join(msg), float(j2.min()), eh))
    return [] if ok_all and j2.min() > 0 and eh <= 1e-9 else ["deriv: %s min J'' %.3e h %.1e" % (msg, j2.min(), eh)]


def _grid_ok(uq, lnY, lnB, lnC, kap, eta, ps) -> tuple:
    grid, bad, worst = np.linspace(1e-5, 1 - 1e-5, 100000), 0, 0.0
    for t in range(len(uq)):
        a = (lnY[t], lnB[t], lnC[t], kap[t])
        jg = float(T.J(grid, expit(uq[t]), eta[t], *a).min())
        jh = float(T.J(ps[t], expit(uq[t]), eta[t], *a))
        worst = max(worst, jh - jg)
        bad += jh > jg + 1e-15 * max(1.0, abs(jh))
    return bad, worst


def k_solver() -> list:
    uq, lnY, lnB, lnC, kap, eta = _cases(np.random.default_rng(P_SOLV), 3000)
    u, it, ug = _solve(uq, lnY, lnB, lnC, kap, eta)
    p_ref, u_ref = _ref(uq, lnY, lnB, lnC, kap, eta)
    ep, eu = float(np.max(np.abs(expit(u) - p_ref))), float(np.max(np.abs(u - u_ref) / np.maximum(1.0, np.abs(u))))
    res = float(np.max(eta * np.abs(T.h_of_u(u, uq, lnY, lnB, lnC, kap, eta)) / np.maximum(1.0, np.abs(u))))
    brk = int(((u < np.minimum(uq, ug) - 1e-12) | (u > np.maximum(uq, ug) + 1e-12)).sum())
    gb, gw = _grid_ok(uq[:600], lnY[:600], lnB[:600], lnC[:600], kap[:600], eta[:600], expit(u[:600]))
    print("solver: 3000 случаев: max |p̂ − p_ref| = %.1e (≤ 1e-12), max |û − u_ref|/max(1,|û|) = %.1e (≤ 1e-10), невязка η|J'|/max(1,|û|) = %.1e (≤ 1e-12), вне скобки [u_q; u_GT]: %d, итераций медиана %d максимум %d (≤ 200); "
          "сетка 1e5 на 600 случаях: J(p̂) выше минимума сетки у %d (max %.1e)" % (ep, eu, res, brk, int(np.median(it)), int(it.max()), gb, gw))
    bad = [] if ep <= 1e-12 and eu <= 1e-10 and res <= 1e-12 and brk == 0 and it.max() <= 200 and gb == 0 else ["solver: p %.1e u %.1e невязка %.1e скобка %d итер %d сетка %d" % (ep, eu, res, brk, it.max(), gb)]
    m, c, o = _pass("a", 2, P_SOLV)
    i, pr = inp(), o["n_it"] >= 0
    lnY, lnB, lnC = np.log(m["Y"]), np.log(m["Bt"]), np.log(m["Ct"])
    kp = np.where(c["on"], c["kappa"], 0.0)
    sel = np.flatnonzero(pr)
    pr_ref, ur = _ref(o["u_q"][sel], lnY[sel], lnB[sel], lnC[sel], kp[sel], o["eta_u"][sel])
    ep2, eu2 = float(np.max(np.abs(expit(o["u_star"][sel]) - pr_ref))), float(np.max(np.abs(o["u_star"][sel] - ur) / np.maximum(1.0, np.abs(ur))))
    print("solver: все %d обработанных пар прохода (мир a, seed %d): max |p̂ − p_ref| = %.1e, max |û − u_ref|/max(1,|û|) = %.1e; итераций максимум %d" % (len(sel), P_SOLV, ep2, eu2, int(o["n_it"].max())))
    return bad + ([] if ep2 <= 1e-12 and eu2 <= 1e-10 and o["n_it"].max() <= 200 else ["solver (проход): p %.1e u %.1e" % (ep2, eu2)]) + ([] if len(sel) == len(i["d"]) - 1 else ["обработано %d пар ≠ n − 1" % len(sel)])


def k_beqc() -> list:
    bad, rows = [], []
    for q in (0.73, 0.5, 0.123):
        us, it, ug = T.prox_step(float(logit(q)), 0.7, 0.3, 0.3, 0.1, 14.85)
        rows.append(us == float(logit(q)) and it == 0 and ug == us)
    uq = float(logit(0.73))
    us, it, _ = T.prox_step(uq, 0.7, 0.3, 0.3, 0.0, 14.85)
    al = 0.02
    nx = float(expit(logit((1 - al) * expit(us) + al / 2)))
    print("beqc: prox_step при ln C = ln B: u* == u_q побитно, итераций 0: %s; q = 0,73, α = 0,02: p* = %.17g, π_next = %.17g (формула (1 − α)q + α/2 = 0,7254)" % (all(rows), float(expit(us)), nx))
    bad += [] if all(rows) and it == 0 and abs(nx - 0.7254) <= 1e-15 else ["beqc: шаг / печать"]
    i = inp()
    m = GS.make("a", i, 2, P_SYN)
    c = GS.ctrl(m["Y"], m["Bt"], m["Bt"], i["s"], i["d"], i["tp"], i["gap"])
    a = (m["Y"], m["Bt"], m["Bt"], i["s"], i["d"], i["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"])
    oi, og = T.pass_(*a, "it"), K.pass_(*a, "g")
    same = all(np.array_equal(oi[k], og[k]) for k in ("pi", "pi0", "pi1", "X", "F")) and int(oi["n_it"].max()) == 0
    print("beqc: проход при C̃ ≡ B̃: π, π₀, π₁, X, F IT = GT побитно и итераций решателя 0: %s" % same)
    return bad + ([] if same else ["beqc: проход IT ≠ GT при C̃ ≡ B̃"])


def k_overshoot() -> list:
    lnY, e, q, al = 0.6, 14.85, 0.5, 0.02
    us, it, ug = T.prox_step(0.0, lnY, 0.0, 1.0, 0.0, e)
    pg, ps = float(expit(ug)), float(expit(us))
    A = (lnY, 0.0, 1.0, 0.0)
    g0, res = float(T.dL(q, *A)), us + e * (1 - np.exp(lnY - ps))
    L = lambda p: float(T.L(p, *A))
    J = lambda p: float(T.J(p, q, e, *A))
    mix = lambda p: (1 - al) * p + al / 2
    want = dict(g0=(-0.10517, g0), p_gt=(0.82661, pg), p_star=(0.578817, ps), L_q=(0.005171, L(q)), L_gt=(0.023842, L(pg)), L_star=(0.000226, L(ps)), J_star=(0.001066, J(ps)), J_gt=(0.039460, J(pg)),
                mix_gt=(0.82008, mix(pg)), mix_it=(0.577241, mix(ps)))
    bad = ["overshoot %s: %.6f ≠ %.6f" % (k, v[1], v[0]) for k, v in want.items() if abs(v[0] - v[1]) > (5e-6 if k == "mix_gt" else 1e-6)]    # mix_gt в карточке округлено до 5 знаков (0,82008 ≈ 0,820078): допуск половины единицы 5-го знака
    print("overshoot: p_GT = %.6f (за p° = 0,6), p* = %.6f ∈ (½; 0,6), итераций %d, невязка %.1e; L(q) %.6f, L(p_GT) %.6f, L(p*) %.6f; J(p*) %.6f < J(p_GT) %.6f; после подмешивания GT %.5f, IT %.6f"
          % (pg, ps, it, res, L(q), L(pg), L(ps), J(ps), J(pg), mix(pg), mix(ps)))
    return bad + ([] if 0.5 < ps < 0.6 and pg > 0.6 and J(ps) < J(pg) and abs(res) <= 1e-12 else ["overshoot: порядок / невязка"])


def _corrupt(m, c, i, D) -> tuple:
    late, after = i["tp"] > D, i["d"] > D
    return (np.where(late, m["Y"] * 7.0, m["Y"]), np.where(after, m["Bt"] * 1.7, m["Bt"]), np.where(after, m["Ct"] * 0.6, m["Ct"]), np.where(after, 1 - i["s"], i["s"]),
            np.where(after, c["kappa"] + 0.3, c["kappa"]), np.where(after, ~c["on"], c["on"]), np.where(after, c["eta"] * 3, c["eta"]), np.where(after, 0.05, c["a0"]), np.where(after, 0.05, c["a1"]))


def _early(tp, d):
    d, tp = np.asarray(d), np.asarray(tp)
    return d[np.clip(np.searchsorted(d, tp, side="left") - 1, 0, len(d) - 1)]


def k_pit() -> list:
    m, c, o0 = _pass("a", 2, P_PIT)
    i, bad = inp(), []
    closes = [p for p in range(1500, len(i["d"])) if i["d"][p] in set(i["tp"])]
    for p in (400, 1200, closes[0]):
        D = i["d"][p]
        args = _corrupt(m, c, i, D)
        o1 = T.pass_(args[0], args[1], args[2], args[3], i["d"], i["tp"], *args[4:])
        le, pj = i["d"] <= D, np.asarray(E1.closed_date(i["tp"], i["d"])) <= D
        same = all(np.array_equal(o0[k][le], o1[k][le]) for k in ("pi", "pi0", "pi1", "X", "F")) and all(np.array_equal(o0[k][pj], o1[k][pj], equal_nan=True) for k in ("g", "u_q", "u_star", "q_eq_pi", "n_it"))
        orig, E1.closed_date = E1.closed_date, _early
        try:
            try:
                o2 = T.pass_(args[0], args[1], args[2], args[3], i["d"], i["tp"], *args[4:])
                o3 = T.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"])
                caught = not np.array_equal(o2["pi"][le], o3["pi"][le])
            except SystemExit:
                caught = True
        finally:
            E1.closed_date = orig
        print("pit %s (позиция %d): порча Y пар t⁺ > D и B, C, s, κ, η, α дней > D — π, π₀, π₁, X, F дней ≤ D и u_q, u*, q_eq_pi, g пар t⁺ ≤ D побитно %s; мутант «закрыто + 1» пойман: %s" % (str(D)[:10], p, same, caught))
        bad += [] if same and caught else ["pit %s: честный %s, мутант пойман %s" % (str(D)[:10], same, caught)]
    return bad


def k_nest() -> list:
    r, bad = K.inputs_real(), []
    rk = r["rck"]
    c = E1.run(np.asarray(r["Y"]), r["B"], r["C"], r["s"], r["d"], r["tp"])
    o = T.pass_(r["Y"], r["B"], r["C"], r["s"], r["d"], r["tp"], r["kappa"], r["on"], c["eta"], c["a0"], c["a1"], "dl")
    for a, name in ((o["pi"], "pi"), (o["X"], "X1_R"), (o["F"], "F")):
        d = float(np.max(np.abs(a - rk[name].to_numpy())))
        print("nest: ветка dl, реальные данные: max |%s − rck.%s| = %.1e" % (name, name, d))
        bad += [] if d == 0.0 else ["nest %s: %.1e" % (name, d)]
    i = inp()
    m, cs, og = _pass("a", 2, P_PIT, "gt")
    ok_g = all(np.array_equal(og[k], K.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], cs["kappa"], cs["on"], cs["eta"], cs["a0"], cs["a1"], "g")[k]) for k in ("pi", "pi0", "pi1", "X", "F"))
    od = T.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], cs["kappa"], cs["on"], cs["eta"], cs["a0"], cs["a1"], "dl")
    ok_d = (od["pi"] == cs["pi"]).all() and (od["X"] == cs["X1"]).all() and (od["F"] == cs["F"]).all()
    z = T.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], cs["kappa"], cs["on"], np.zeros(len(m["Y"])), cs["a0"], cs["a1"])
    dz = float(np.max(np.abs(z["pi"] - 0.5)))
    o9 = T.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], cs["kappa"], cs["on"], cs["eta"] * 1e-9, cs["a0"], cs["a1"])
    pr = o9["n_it"] >= 0
    dit, dgt = (o9["u_star"] - o9["u_q"])[pr], (o9["u_gt"] - o9["u_q"])[pr]
    rel = float(np.max(np.abs(dit - dgt) - 1e-6 * np.abs(dgt)))
    print("nest: синтетика: step=gt = wgt_core.pass_ (π, π₀, π₁, X, F) побитно %s; dl = E1.run (π, X1, F) побитно %s; η ≡ 0 ⇒ max |π − ½| = %.1e; η = 1e-9·η_ctrl: max(|Δu_IT − Δu_GT| − 1e-6|Δu_GT|) = %.1e (≤ 1e-15) на %d парах"
          % (ok_g, ok_d, dz, rel, int(pr.sum())))
    bad += [] if ok_g and ok_d and dz <= 1e-15 and rel <= 1e-15 else ["nest: gt %s dl %s η≡0 %.1e η→0 %.1e" % (ok_g, ok_d, dz, rel)]
    try:
        T.pass_(r["Y"], r["B"], r["C"], r["s"], r["d"], r["tp"], r["kappa"], r["on"], c["eta"], c["a0"], c["a1"], "it")
        bad.append("сторож: шаг it на реальной RV не отказан")
    except SystemExit:
        print("nest: сторож — шаг it на реальной RV отказан")
    return bad


def k_eta() -> list:
    _, c, o = _pass()
    ok = all(np.array_equal(o[k], c[k], equal_nan=True) for k in ("eta", "a0", "a1"))
    print("eta: η, α₀, α₁ прохода IT = выход E1.run контроля побитно: %s" % ok)
    return [] if ok else ["eta/alpha ≠ контрольным"]


def qpi_struct(d, tp, s) -> tuple:
    """Структурно (только d, t⁺, s; без RV): пары, у которых цепочку s_j между концом дня d_j и обработкой обновила другая пара. -> (индексы q ≠ π, число обработанных, {лаг i − j: число})."""
    n, avail = len(d), np.asarray(E1.closed_date(np.asarray(tp), np.asarray(d)))
    order, ptr, ver, vis, bad, lag, done = np.argsort(avail, kind="stable"), 0, [0, 0], {}, [], {}, 0
    for i in range(n):
        while ptr < n and avail[order[ptr]] <= d[i]:
            j = order[ptr]
            ptr += 1
            k = int(s[j])
            if ver[k] != vis[j]:
                bad.append(int(j))
            ver[k] += 1
            done += 1
            lag[int(i - j)] = lag.get(int(i - j), 0) + 1
        vis[i] = ver[int(s[i])]
    return bad, done, lag


def k_qpi() -> list:
    i, bad = inp(), []
    qb, done, lag = qpi_struct(i["d"], i["tp"], i["s"])
    nd = pd.Series(np.asarray(E1.closed_date(i["tp"], i["d"]))).value_counts()
    print("qpi: реальный календарь (d, t⁺, s; без RV): обработано %d пар, q ≠ π_i у %d, лаги i − j: %s; дней с двумя и более парами: %d" % (done, len(qb), lag, int((nd > 1).sum())))
    bad += [] if not qb and lag == {1: done} and done == len(i["d"]) - 1 else ["qpi: на реальном календаре есть q ≠ π_i или лаг ≠ 1"]
    m, c, o = _pass("a", 2, P_QPI)
    pr = o["n_it"] >= 0
    lnY, lnB, lnC, kp = np.log(m["Y"]), np.log(m["Bt"]), np.log(m["Ct"]), np.where(c["on"], c["kappa"], 0.0)
    fr = np.exp(T.ln_f(o["pi"], lnB, lnC, kp)) / o["F_issued"] - 1.0
    ef = float(np.max(np.abs(fr)))
    print("qpi: проход: q_eq_pi = True у всех %d обработанных пар: %s; число q ≠ π_i = %d; max |F_i(π_i)/F_issued,i − 1| = %.1e (≤ 1e-14)" % (int(pr.sum()), bool(o["q_eq_pi"][pr].all()), int((~o["q_eq_pi"][pr]).sum()), ef))
    bad += [] if o["q_eq_pi"][pr].all() and ef <= 1e-14 else ["qpi: проход q ≠ π или F_i(π_i)"]
    d = np.array(["2020-01-0%d" % x for x in range(1, 7)], "datetime64[ns]")
    tp = np.array([d[1], d[3], d[4], d[4], d[5], d[5] + np.timedelta64(1, "D")])
    one = np.ones(6)
    a = (np.array([1.2, 0.7, 2.0, 1.0, 0.9, 1.1]), one, np.full(6, np.e), np.array([0, 0, 0, 0, 0, 1]), d, tp, np.zeros(6), np.zeros(6, bool), np.full(6, 2.0), np.full(6, 0.1), np.full(6, 0.1))
    oi, og = T.pass_(*a, "it"), K.pass_(*a, "g")
    false_pass = sorted(int(j) for j in np.flatnonzero(~oi["q_eq_pi"] & (oi["n_it"] >= 0)))
    qs, _, _ = qpi_struct(d, tp, a[3])
    print("qpi: искусственный календарь (6 дат, задержанная пара и две пары в один день): q ≠ π у пар %s (ожидается [2, 3]), структурно %s; шаг gt = wgt_core.pass_ побитно: %s" % (false_pass, sorted(qs), bool(np.array_equal(T.pass_(*a, "gt")["pi"], og["pi"]))))
    return bad + ([] if false_pass == [2, 3] and sorted(qs) == [2, 3] and np.array_equal(T.pass_(*a, "gt")["pi"], og["pi"]) else ["qpi: искусственный календарь"])


def k_finite() -> list:
    bad, al, mx = [], 0.02, 0
    for r in (1e8, 1e-8, 1e4, 1e100, 1e-100):
        for c in (0.3, -0.3, 1e-9):
            for q in (0.005, 0.5, 0.995):
                for e in (0.1, 14.85, 1e3):
                    uq = float(logit(q))
                    lnY = float(np.log(r)) + float(T.ln_f(q, 0.0, c, 0.0))
                    try:
                        us, it, _ = T.prox_step(uq, lnY, 0.0, c, 0.0, e)
                        pn = float(expit(logit((1 - al) * expit(us) + al / 2)))
                        ok = np.isfinite(us) and al / 2 - 1e-15 <= pn <= 1 - al / 2 + 1e-15
                        mx = max(mx, it)
                    except T.ITSolverError as ex:
                        ok = False
                        bad.append("finite скаляр: ITSolverError r=%g c=%g q=%g η=%g: %s" % (r, c, q, e, ex))
                    bad += [] if ok else ["finite скаляр r=%g c=%g q=%g η=%g" % (r, c, q, e)]
    print("finite: скаляр Y/F ∈ {1e8, 1e-8, 1e4, 1e100, 1e-100} × c × q × η: u*, π_next конечны, π ∈ [α/2; 1 − α/2]: %s; итераций максимум %d" % (not bad, mx))
    for w in ("g_inj", "g_stress", "g_cal"):
        m, c, o = _pass(w, 2, P_FIN)
        lg = logit(np.clip(np.column_stack([o["pi0"], o["pi1"]]), 1e-300, 1 - 1e-16))
        ok = np.isfinite(o["F"]).all() and (o["F"] > 0).all() and np.isfinite(lg).all() and o["pi"].min() >= 0.005 - 1e-12 and o["pi"].max() <= 0.995 + 1e-12 and np.isfinite(o["u_star"][o["n_it"] >= 0]).all()
        print("finite: мир %s — F > 0 и конечен, π ∈ [0,005; 0,995], логиты конечны, решатель сошёлся на всех парах (итераций максимум %d): %s" % (w, int(o["n_it"].max()), bool(ok)))
        bad += [] if ok else ["finite %s" % w]
    m, c, o = _pass("a", 2, P_FIN)
    i, Y2 = inp(), m["Y"].copy()
    Y2[7] = np.nan
    try:
        T.pass_(Y2, m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"])
        bad.append("NaN во входе не отказан")
    except SystemExit as e:
        print("finite: NaN во входе — SystemExit: %s" % str(e)[:70])
    return bad


def _eq(a, b) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_eq(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    return bool(a == b or (a != a and b != b))


def k_syn() -> list:
    i, bad = inp(), []
    for w in ("a", "c"):
        a, b = S.repeat(i, 2, w, P_SYN, "gt"), GS.repeat(i, 2, w, P_SYN, True)
        ok = _eq(a, b)
        print("syn: wit_syn.repeat(step=gt) = wgt_syn.repeat побитно по всем полям (мир %s): %s" % (w, ok))
        bad += [] if ok else ["syn: repeat(gt) ≠ wgt_syn.repeat, мир %s" % w]
    bad += [] if S.make is GS.make and S.ctrl is GS.ctrl else ["миры не wgt_syn.make / ctrl"]
    seen, orig = [], pd.read_parquet
    pd.read_parquet = lambda p, *a, **kw: seen.append((str(p), kw.get("columns"))) or orig(p, *a, **kw)
    try:
        K.inputs_syn()
    finally:
        pd.read_parquet = orig
    leak = [t for t in seen if (t[1] is None and any(x in t[0] for x in ("rck", "x1", "k1", "k23"))) or (t[1] is not None and "rv" in t[1]) or ("rck" in t[0] and not (t[1] is not None and set(t[1]) <= {"d", "t_plus", "C"}))]
    bad += [] if not leak and seen else ["inputs_syn читает rv или лишние колонки rck: %s" % leak]
    print("syn: inputs_syn: чтений parquet %d, явные списки колонок, rv, π, η, α, κ не читаются: %s" % (len(seen), not leak))
    return bad


def _calls(tree, name):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and name in (getattr(n.func, "attr", None), getattr(n.func, "id", None))]


def k_iso() -> list:
    bad, base = [], ROOT / "models_v2/s18"
    trees = {m: ast.parse((base / ("wit_%s.py" % m)).read_text(encoding="utf-8")) for m in ("core", "syn", "chk", "pre", "run")}
    comp = next((f for f in ast.walk(trees["run"]) if isinstance(f, ast.FunctionDef) and f.name == "compute"), None)
    body = [b for b in (comp.body if comp else []) if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))]
    first = bool(body) and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Call) and getattr(body[0].value.func, "attr", "") == "require"
    bad += [] if first else ["wit_run.compute: первым действием не require"]
    bad += ["wit_%s: вызов allow_real_it" % m for m in ("core", "syn", "chk", "pre") if _calls(trees[m], "allow_real_it")]
    users = [f.name for m in ("core", "chk", "pre", "syn") for f in ast.walk(trees[m]) if isinstance(f, ast.FunctionDef) and _calls(f, "inputs_real")]
    bad += [] if users == ["k_nest"] else ["inputs_real вызывается не только из k_nest: %s" % users]
    for m in ("chk", "run"):
        bad += [] if any(isinstance(n, ast.If) and "__main__" in ast.unparse(n.test) for n in trees[m].body) else ["wit_%s: нет if __name__ == '__main__'" % m]
    before, gsha = snapshot(), {p.name: sha(p) for p in sorted(base.glob("wgt_*.py")) + sorted(GTD.glob("*"))}
    from models_v2.s18 import wit_run as RUN
    try:
        RUN.check()
    except SystemExit:
        pass
    bad += [] if snapshot() == before and gsha == {p.name: sha(p) for p in sorted(base.glob("wgt_*.py")) + sorted(GTD.glob("*"))} else ["wit_run.check изменил файлы"]
    conn = "IT" in tuple(GU.WAVE_TEAMS.get("W14", ()))
    sc = GU.team_scan("IT")
    print("iso: compute первым require %s; inputs_real только в k_nest %s; main-guard; wit_run.check не пишет; sha wgt_*, GT/* не менялись; W14 подключена: %s; team_scan(IT): нарушений %d" % (first, users == ["k_nest"], conn, len(sc)))
    return bad + (["скан IT: %s" % x for x in sc] if conn else [])


def k_reg() -> list:
    import json
    from models_v2.s18 import w1_reg_w2 as RW2
    p = OUTD / "REG.json"
    if not p.exists():
        return ["нет REG.json"]
    m = json.loads(p.read_text(encoding="utf-8"))
    bad = [] if m.get("team") == "IT" and m.get("card_sha256") == sha(OUTD / "CARD.md") else ["REG.json: team ≠ IT или card_sha256 ≠ sha256 CARD.md"]
    try:
        rows, _, _, roles = RW2.rows_roles(m, sha(p), "IT")
        got = {r[0]: (roles.get(r[0]) if isinstance(roles.get(r[0]), str) else roles.get(r[0], {}).get("role", "main")) for r in rows}
        bad += [] if got == {"W14-IT1": "main"} else ["роли REG.json %s ≠ {W14-IT1: main}" % got]
        print("reg: строки %s; роли %s" % ([r[0] for r in rows], got))
    except (SystemExit, KeyError, StopIteration) as e:
        bad.append("REG.json по правилам w1_reg_w2: %r" % (e,))
    return bad


CHECKS = dict(deriv=k_deriv, solver=k_solver, beqc=k_beqc, overshoot=k_overshoot, pit=k_pit, nest=k_nest, eta=k_eta, qpi=k_qpi, finite=k_finite, syn=k_syn, iso=k_iso, reg=k_reg)


def run_pre(names=None) -> dict:
    out = {}
    for k, f in CHECKS.items():
        if names and k not in names:
            continue
        t0 = time.time()
        out[k] = f()
        print("%s: %s (%.0f с)" % (k, "ok" if not out[k] else "FAIL " + "; ".join(out[k]), time.time() - t0), flush=True)
    return out
