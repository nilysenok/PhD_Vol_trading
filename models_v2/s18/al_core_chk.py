"""S-AL (Ж-270; `GATES_AL.md` C.G1–C.G4), лист AL-CORE: проверки правила К1, общего прохода, мира синтетики и PIT. ТОЛЬКО ЧТЕНИЕ:
sha256 выходов `AL/`, `CHECKPOINT.json`, `ALL_TRIALS.csv` до и после. Мутанты кода — копии модулей через `AL_MUT_DIR` (класс № 181): al_world.py и al_rule.py оттуда подхватываются первыми;
сверх этого каждая проверка сама показывает, что её сравнение ловит подложенную ошибку (мутанты AL-M1, M11, M12, M2, M3, M7, M6, M14).
Запуск: `python3 -W ignore -m models_v2.s18.al_core_chk --check-rule | --check-nest | --check-world | --check-pit`."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import ast
import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _mod(name: str):
    d = os.environ.get("AL_MUT_DIR")
    if d and (Path(d) / (name + ".py")).exists():
        s = importlib.util.spec_from_file_location("models_v2.s18." + name, Path(d) / (name + ".py"))
        m = importlib.util.module_from_spec(s)
        sys.modules["models_v2.s18." + name] = m
        s.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18." + name)


AWD, AR = _mod("al_world"), _mod("al_rule")
from models_v2.s18 import al_spec_chk as SC  # noqa: E402
from models_v2.s18 import amd_guard as G  # noqa: E402
from models_v2.s18 import cm_model as CM  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402

ROOT, LAMS = AWD.ROOT, RW.LAMS
OUTS = [ROOT / "data/regen/harj_struct/AL", ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"]
KNOWN = [({1e-1: [-1, -1, 1], 1e-2: [-3, -3, 1], 1e-3: [-2, -2, 1]}, 1e-2), ({1e-1: [-1, -1, -1], 1e-2: [-3, -3, 1], 1e-3: [-9, -9, 1]}, 1e-1),
         ({1e-1: [-1, -1, 1], 1e-2: [-1, -1, 1], 1e-3: [-0.5, -0.5, 0]}, 1e-1), ({1e-1: [1, 1, -1], 1e-2: [1, -1, 1], 1e-3: [-1, 1, 1]}, 0.0)]


def snap() -> str:
    h = hashlib.sha256()
    for p in OUTS:
        for f in sorted(p.rglob("*")) if p.is_dir() else [p]:
            if f.is_file():
                h.update(str(f).encode() + f.read_bytes())
    return h.hexdigest()[:16]


def same(p: dict, q: dict, skip=("tie",)) -> bool:
    ks = [k for k in p if k not in skip]
    return ks == [k for k in q if k not in skip] and all(np.array_equal(np.asarray(p[k], float), np.asarray(q[k], float), equal_nan=True) for k in ks)


def gs_of(n: int, seed: int = 20261114) -> list:
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        g = {lam: [float(v) for v in rng.normal(-0.0005 * (i % 3), 0.001, 3)] for lam in LAMS}
        if i % 7 == 0:
            g[1e-2] = list(g[1e-1])             # ничья с точным равенством Ḡ
        out.append(g)
    return out


def rule_findings(dec, n: int = 10000) -> list:
    """Сравнение правила `dec(G, tie)` с эталонами: large ≡ r_walk.decide, gbar ≡ decide_ref, без ничьей новое = старое, известные ответы."""
    bad = []
    for i, g in enumerate(gs_of(n)):
        o, rf = RW.decide(g, "blocks"), SC.decide_ref(g, "gbar")
        if dec(g, "large") != o:
            bad.append("large ≠ r_walk.decide (G #%d)" % i)
        if dec(g, "gbar") != rf:
            bad.append("gbar ≠ decide_ref (G #%d)" % i)
        if not AR.tied(g) and dec(g, "gbar")[0] != o[0]:
            bad.append("без ничьей новое ≠ старому (G #%d)" % i)
        if len(bad) > 2:
            break
    bad += ["известный ответ %s: %s ≠ %s" % (k, dec(k, "gbar")[0], want) for k, want in KNOWN if dec(k, "gbar")[0] != want]
    return bad


def _m11(g, tie="gbar"):    # AL-M11: argmin Ḡ по всем допущенным, а не по ничьей T
    lam, w = AR.decide_al(g, "large")
    ok = [x for x in LAMS if w[x] >= RW.MIN_W]
    return (lam if not ok or tie == "large" else min(ok, key=lambda x: (sum(g[x]) / 3, -x))), w


def _m12(kind):
    def f(g, tie="gbar"):
        lam, w = AR.decide_al(g, "large")
        ok = [x for x in LAMS if w[x] >= RW.MIN_W]
        T = [x for x in ok if w[x] == max(w[k] for k in ok)] if ok else []
        if not T or len(T) == 1 or tie == "large":
            return lam, w
        gb = {x: (sum(g[x][:2]) / 2 if kind == "two" else sum(g[x]) / 3) for x in T}
        best = max(gb.values()) if kind == "argmax" else min(gb.values())
        return (min if kind == "small" else max)(x for x in T if gb[x] == best), w
    return f


def check_rule() -> list:
    bad = rule_findings(AR.decide_al)
    for nm, mut in (("AL-M1", lambda g, t="gbar": AR.decide_al(g, "gbar")), ("AL-M11", _m11), ("AL-M12 argmax", _m12("argmax")), ("AL-M12 меньший λ", _m12("small")), ("AL-M12 два блока", _m12("two"))):
        if not rule_findings(mut, 2000):
            bad.append("мутант %s не пойман" % nm)
    print("правило К1: 10 000 G; ничьих %d; мутантов 5" % sum(AR.tied(g) for g in gs_of(10000)))
    return bad


def _months() -> tuple:
    w = AWD.world()
    act = [a for a, _ in RW.month_bounds(w["cs"]["AM"]) if w["n_pool"][a] >= RW.MIN_POOL]
    return w, act


def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def check_nest() -> list:
    bad, (w, act), y = [], _months(), AWD.y_of("mem", "tune", 0)
    for kind in AWD.KINDS:
        c = AWD.ctx(kind, y)
        c8, mb = c.x["C"].to_numpy(float), dict(RW.month_bounds(c))
        for a in (act[0], act[len(act) // 2], act[-1]):
            P, days = AR.RL.pool_of("CK", c.D, c.x, a), c.dp[a:mb[a]]
            m, ref = AR.month2(c, P, days, c8[a:mb[a]]), RW.fit_month(c, P, days, c8[a:mb[a]], "R", "blocks")
            wv = _quiet(RW.walk_variant, "rck", c, positions=[a], spec=("CK", "R", "blocks"))[0][2]
            tag = "%s, месяц %d" % (kind, a)
            if not (same(m["old"], ref) and same(m["old"], wv)):
                bad.append("old ≠ r_walk.fit_month / walk_variant (%s)" % tag)
            if not np.array_equal(m["old"]["G"], m["new"]["G"], equal_nan=True):
                bad.append("G новой ≠ G старой (%s)" % tag)
            if not m["new"]["tie"] and not same(m["old"], m["new"]):
                bad.append("без ничьей new ≠ old (%s)" % tag)
            fr = AR.walk2(c, [a])
            ref_df = RW.assemble("rck", c, [(a, mb[a], wv)])
            if not ref_df.equals(fr["old"][list(ref_df.columns)]):
                bad.append("walk2['old'] ≠ assemble(walk_variant) (%s)" % tag)
            if kind == "AM" and a == act[0]:
                mut = dict(m["old"], c=m["old"]["c"] * (1 + 1e-9))      # AL-M2: c пересчитан иначе
                mut2 = dict(m["old"], theta=np.asarray(m["old"]["theta"]) + 1e-12)
                if same(mut, ref) or same(mut2, ref):
                    bad.append("мутант AL-M2 не пойман")
    return bad


def feat_ok(c, kind: str) -> bool:
    f, (x, _, _) = AWD._feat(kind), AWD.window()
    i = f.index.get_indexer(pd.DatetimeIndex(x["d"]))
    return all(np.array_equal(getattr(c.D, a), f[b].to_numpy(float)[i]) for a, b in (("Hc", "Hc"), ("Hp", "Hp"), ("sc", "sc"), ("sp", "sp"), ("su", "su"))) and \
        np.array_equal(c.D.zc, np.log(f["c"].to_numpy(float)[i] / f["c_m"].to_numpy(float)[i]))


def lnf0_of(pi_shift: float = 0.0) -> np.ndarray:
    x, _, w5 = AWD.window()
    pi, on = x["pi"].to_numpy(float) + pi_shift, (w5["gap"].to_numpy() == 1) & w5["refit_date"].notna().to_numpy()
    return (1.0 - pi) * np.log(x["M"].to_numpy(float)) + pi * np.log(x["C"].to_numpy(float)) + np.where(on, w5["beta"].to_numpy(float), 0.0)


def check_world() -> list:
    bad, w, y = [], AWD.world(), AWD.y_of("mem", "tune", 0)
    bad += ["READ_LOG: %s" % AWD.AW.check_guard()] if AWD.AW.check_guard() else []
    for k in AWD.KINDS:
        c = AWD.ctx(k, y)
        if not feat_ok(c, k):
            bad.append("%s: признаки ≠ feat_%s.parquet" % (k, k.lower()))
        if not (c.lnf0 == lnf0_of()).all() or not (c.lnf0 == w["lnf0"]).all():
            bad.append("lnf0 %s ≠ формуле W5-G побитно" % k)
        if not (c.rv == y).all() or not np.isnan(c.D.labc).all() or not np.isnan(c.D.labp).all():
            bad.append("%s: rv не Y или метки не NaN" % k)
    if AWD.g_s("mem") != 0.0027506422160194213:
        bad.append("g_s(mem) = %r" % AWD.g_s("mem"))
    bad += ["g_s(%s) = %r ≠ %r" % (s, AWD.g_s(s), AWD.GS[s]) for s in ("int", "weak") if abs(AWD.g_s(s) - AWD.GS[s]) > 1e-12]
    if not (AWD.y_of("null", "tune", 0) == np.exp(w["lnf0"]) * AWD.z_of("tune", 0)).all() or AWD.z_of("tune", 0).tolist() == AWD.z_of("valid", 0).tolist():
        bad.append("Y(null) ≠ F⁰·Z или наборы сидов совпали")
    if G.leaked():
        bad.append("READ_LOG содержит rv")
    am, amt = AWD.ctx("AM", y), AWD.ctx("AMT", y)
    src = Path(AWD.__file__).read_text(encoding="utf-8")
    if forbidden(src):
        bad.append("al_world импортирует %s" % forbidden(src))
    G.uninstall()
    guard_off = G.installed()
    G.install()
    # мутант пойман, если проверка на нём сработала; здесь True = «не пойман»
    mutants = [("AL-M3 чужие признаки (AMT как AM)", feat_ok(amt, "AM")), ("AL-M3 π не заморожен", bool((am.lnf0 == lnf0_of(0.01)).all())),
               ("AL-M7 rv не заменён", bool((AWD.ctx("AM", y * 1.001).rv == y).all())), ("AL-M7 am_walk.ctx", not forbidden(src + "\nfrom models_v2.s18 import am_walk\n")),
               ("AL-M7 сторож снят", guard_off)]
    return bad + ["мутант %s не пойман" % n for n, missed in mutants if missed]


def forbidden(src: str) -> list:
    bans, found = ("am_walk", "x1_w3_core", "cm_layers"), []
    for n in ast.walk(ast.parse(src)):
        names = [n.module or ""] + [a.name for a in n.names] if isinstance(n, ast.ImportFrom) else [a.name for a in n.names] if isinstance(n, ast.Import) else []
        found += [b for b in bans if any(b in s for s in names)]
    return found


KEYS = ["lam", "c", "m", "n_train", "C", "w_1e-1", "w_1e-2", "w_1e-3"] + ["G_%s_b%d" % (k, b) for k in RW.LK for b in (1, 2, 3)] + list(CM.NAMES["CK"])


def _pit_run(kind: str, a: int, y, y2, walker, pool_patch=None) -> list:
    orig = AR.RL.pool_of
    if pool_patch:
        AR.RL.pool_of = pool_patch(orig)
    try:
        res = [walker(AWD.ctx(kind, yy), [a]) for yy in (y, y2)]
    finally:
        AR.RL.pool_of = orig
    return [k for p in ("old", "new") for k in KEYS if not np.array_equal(res[0][p][k].to_numpy(), res[1][p][k].to_numpy(), equal_nan=True)]


def check_pit() -> list:
    bad, (w, act), y = [], _months(), AWD.y_of("mem", "tune", 0)
    a = act[len(act) // 2]
    x, _, _ = AWD.window()
    y2 = np.where(pd.DatetimeIndex(x["t_plus"]) > x["d"].iloc[a], y * 1.7, y)
    if (y2 == y).all():
        return ["порча Y не затронула ни одной пары"]
    diff = _pit_run("AM", a, y, y2, AR.walk2)
    if diff:
        bad.append("порча t⁺ > D меняет %s" % sorted(set(diff)))
    if not _pit_run("AM", a, y, y2, AR.walk2, lambda o: (lambda arch, D, x_, a_: o(arch, D, x_, a_ + 1))):
        bad.append("мутант AL-M6 («закрыто + 1» в пуле) не пойман")
    uses = lambda s: any(isinstance(n, ast.Attribute) and n.attr == "walk2" for n in ast.walk(ast.parse(s)))
    me = inspect.getsource(check_pit)
    if not uses(me) or uses(me.replace("AR.walk2", "RW.walk_variant")):
        bad.append("мутант AL-M14 (проверка в обход walk2) не пойман")
    return bad


CMDS = {"--check-rule": check_rule, "--check-nest": check_nest, "--check-world": check_world, "--check-pit": check_pit}


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) != 1 or a[0] not in CMDS:
        print("usage: python3 -W ignore -m models_v2.s18.al_core_chk " + " | ".join(CMDS))
        return 2
    s0 = snap()
    bad = CMDS[a[0]]()
    if snap() != s0:
        bad.append("sha выходов, CHECKPOINT или ALL_TRIALS изменились")
    print("%s: %s" % (a[0], "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
