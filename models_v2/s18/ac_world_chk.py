"""S-AC, лист AC-CORE: проверки `ac_world` (W.G1–W.G3), только чтение; мутанты AC-M1, M2, M3, M8, M16, M17, M18, M21, M23 — внутри проверок.
Запуск: `python3 -W ignore -m models_v2.s18.ac_world --check-fixed --check-pit | --check-nest | --check-path`. Только настроечный набор r = 0; проверочный не вызывается."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
from models_v2.s18 import amd_guard as G

G.install()

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import ac_world as AC
from models_v2.s18 import al_rule as AR
from models_v2.s18 import al_world as AL
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s16 import x1_ya_walk as YA

KINDS3, TOL = ("mem", "int", "weak", "null"), 1e-12


def _z(s: str) -> np.ndarray:
    return AC.z_of("tune", 0, AC.SCEN[s][1])


def fixed() -> list:
    bad = []
    for s in AC.SCEN:
        z, c = _z(s), AC.c_star(s)
        g = AC.generate(c, z)
        nd = int((AC.layers_of(g["Y"], c)["F"].to_numpy() != g["F"]).sum())
        print("%s: итераций Пикара %d, layers(F*·Z, C*).F ≠ F*: %d из %d" % (s, g["iters"], nd, AC.N))
        bad += [] if nd == 0 and g["iters"] <= AC.KMAX else ["%s: не неподвижная точка" % s]
    z, c = _z("mem"), AC.c_star("mem")
    f_al = np.exp(AL.lnF_star("mem"))                          # AC-M1: истина AL (архивные π, β) — не неподвижная точка
    n1 = int((AC.layers_of(f_al * z, c)["F"].to_numpy() != f_al).sum())
    try:
        AC.generate(c, z, kmax=3)
        cut = False
    except SystemExit:
        cut = True                                              # AC-M1: Пикар оборван — отказ
    print("мутанты AC-M1: истина AL — отличий %d из %d (пойман: %s); Пикар kmax = 3 — отказ (пойман: %s)" % (n1, AC.N, n1 > 0, cut))
    return bad + ([] if n1 > 0 and cut else ["AC-M1 не пойман"])


def _same(a, b, m) -> bool:
    return bool((a[m] == b[m]).all())


def pit() -> list:
    return _pit("int") + _pit("weak", mutants=False)


def _pit(s: str, mutants: bool = True) -> list:
    bad, z, c = [], _z(s), AC.c_star(s)
    ref, x = AC.generate(c, z), AL.window()[0]
    d, tp = x["d"].to_numpy(), x["t_plus"].to_numpy()
    pos = YA.month_starts(pd.DatetimeIndex(d))[10::16][:6]
    rng = np.random.default_rng(1)
    for p in pos:
        D, m = d[p], d <= d[p]
        for how in ("x7", "perm"):
            z2 = z.copy()
            z2[tp > D] = z2[tp > D] * 7.0 if how == "x7" else rng.permutation(z2[tp > D])
            g = AC.generate(c, z2)
            ok = all(_same(g[k], ref[k], m) for k in ("F", "pi", "beta"))
            print("%s, D = %s (%s): дней ≤ D %d, F*, π*, β* побитно равны: %s" % (s, pd.Timestamp(D).date(), how, int(m.sum()), ok))
            bad += [] if ok else ["PIT нарушен (%s) при D = %s, %s" % (s, pd.Timestamp(D).date(), how)]
    if not mutants:
        return bad
    D, m = d[pos[2]], d <= d[pos[2]]
    lead = lambda y: np.r_[y[1:], y[-1]]                      # AC-M2: Y следующей пары в состоянии дня d
    z2 = z.copy()
    z2[tp > D] *= 7.0
    caught = not _same(_lead_gen(c, z, lead)["F"], _lead_gen(c, z2, lead)["F"], m)
    print("мутант AC-M2 «Y следующей пары в состоянии дня d»: будущее изменило F* до D: %s (пойман: %s)" % (caught, caught))
    y2 = ref["Y"].copy()
    y2[tp > D] *= 7.0
    cfg8 = x["C"].to_numpy(float)
    L0, L1 = AC.layers_of(ref["Y"], cfg8), AC.layers_of(y2, cfg8)
    ok0 = all(_same(L0[k].to_numpy(), L1[k].to_numpy(), m) for k in ("pi", "beta_gap"))
    M0, M1 = AC.layers_of(lead(ref["Y"]), cfg8), AC.layers_of(lead(y2), cfg8)
    c8 = not all(_same(M0[k].to_numpy(), M1[k].to_numpy(), m) for k in ("pi", "beta_gap"))
    print("L⁰ (уровень Б): π⁰, β⁰ дней ≤ D при порче Y пар t⁺ > D побитно равны: %s; мутант AC-M8 (Y со сдвигом +1) пойман: %s" % (ok0, c8))
    return bad + ([] if caught and ok0 and c8 else ["мутант AC-M2/M8 не пойман или L⁰ не PIT"])


def _lead_gen(c, z, lead, kmax: int = 60) -> dict:
    f = np.exp(AL.world()["lnf0"]).copy()
    for _ in range(kmax):
        f = AC.layers_of(lead(f * z), c)["F"].to_numpy(float)
    return dict(F=f)


def _parts(c, ctx) -> list:
    return [(a, b, dict(C=c[a:b], n_train=0, active=False, theta=np.zeros(6), w=(np.nan,) * 3, G=np.full((3, 3), np.nan), lam=np.nan, c=np.nan, m=np.nan))
            for a, b in RW.month_bounds(ctx)]


def nest() -> list:
    bad, x = [], AL.window()[0]
    cfg8 = x["C"].to_numpy(float)
    for s in KINDS3:
        z, c = _z(s), AC.c_star(s)
        g = AC.generate(c, z)
        cb = AC.ctx("AM", "B", g)
        nb = int((RW.assemble("rck", cb, _parts(c, cb))["F"].to_numpy() != g["F"]).sum())
        ra = float(np.max(np.abs(AC.f_a(g, c) / g["F"] - 1.0)))
        e0 = AC.e_of(g["F"], AC.layers_of(g["Y"], c)["F"].to_numpy())
        L0 = AC.layers_of(g["Y"], cfg8)
        r0 = float(np.max(np.abs(np.exp(cb.lnf0) / L0["F"].to_numpy() - 1.0)))
        pi_ok = bool((cb.lv.pi == L0["pi"].to_numpy()).all())
        print("%s: Б (assemble над C*) ≠ F*: %d из %d; А max|F_A/F* − 1| = %.2e; e(F_or,AM) = %r; exp(ctx.lnf0)/L⁰.F − 1: %.2e; π ctx Б = π⁰: %s" % (s, nb, AC.N, ra, e0, r0, pi_ok))
        bad += [] if nb == 0 and ra <= TOL and e0 == 0.0 and r0 <= TOL and pi_ok else ["%s: вложение нарушено" % s]
        if s == "null":
            same = bool((L0["F"].to_numpy() == g["F"]).all())
            print("null: L⁰.F ≡ F* побитно: %s" % same)
            bad += [] if same else ["null: L⁰.F ≠ F*"]
            continue
        fa = AC.f_a(g, cfg8)
        diff = not np.array_equal(fa, L0["F"].to_numpy())                       # AC-M3: пересчитанные слои дали бы F_A = L⁰.F
        arch = not bool((cb.lv.pi == x["pi"].to_numpy(float)).all())            # AC-M17: уровень потери Б — не архивные π
        oracle = AC.e_of(g["F"], np.exp(AL.lnF_star(s if s != "rob" else "int"))) > 0.0      # AC-M16: оракул не через ту же рекурсию — e > 0
        print("   мутанты: AC-M3 (А = слои по Y) пойман: %s; AC-M17 (архивные π) пойман: %s; AC-M16 (оракул вне рекурсии) пойман: %s" % (diff, arch, oracle))
        bad += [] if diff and arch and oracle else ["%s: мутант AC-M3/M16/M17 не пойман" % s]
    return bad


def _calls(path: Path, names: tuple) -> list:
    t = ast.parse(path.read_text(encoding="utf-8"))
    hit = [n.attr if isinstance(n, ast.Attribute) else n.id for n in ast.walk(t) if isinstance(n, (ast.Attribute, ast.Name))]
    imp = [a.name for n in ast.walk(t) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names] + [n.module or "" for n in ast.walk(t) if isinstance(n, ast.ImportFrom)]
    return sorted({h for h in hit + imp if h in names})


def path() -> list:
    bad, z, c = [], _z("int"), AC.c_star("int")
    g = AC.generate(c, z)
    one = bool((g["Y"] == g["F"] * z).all()) and g["z"] is z
    print("Z истины и ряда — один массив (id совпадает), Y = F*·Z побитно: %s" % one)
    bad += [] if one else ["Z не один"]
    for k in AL.KINDS:
        AL._c.pop(k, None)
        n0 = len(G.READ_LOG)
        cx = AC.ctx(k, "B", g)
        feats = sorted(p for p, _ in G.READ_LOG[n0:] if "feat_" in p)
        ok = len(feats) == 1 and feats[0].endswith("AM/feat_%s.parquet" % k.lower()) and bool((cx.rv == g["Y"]).all()) and bool(np.isnan(cx.D.labc).all())
        print("%s: файлы признаков %s; rv ctx = Y: %s" % (k, [Path(f).name for f in feats], bool((cx.rv == g["Y"]).all())))
        bad += [] if ok else ["%s: ctx читает не только свои признаки или rv ≠ Y" % k]
    c1 = AL.ctx("AM", np.ones(AC.N))
    m23 = not bool((c1.rv == g["Y"]).all())                                       # AC-M23: ctx на rv ≡ 1 мира
    m21 = not bool((g["F"] * AC.z_of("tune", 1, "cal") == g["Y"]).all())          # AC-M21: другой Z у ряда
    print("мутанты: AC-M23 (ctx на rv ≡ 1) пойман: %s; AC-M21 (другой Z) пойман: %s" % (m23, m21))
    here = Path(__file__).parent
    names = ("am_walk", "fit_month", "walk_variant", "read_parquet")
    own = _calls(here / "ac_world.py", names)
    print("ac_world.py: прямые обращения к am_walk / fit_month / walk_variant / read_parquet: %s" % (own or "нет"))
    cx = AC.ctx("AM", "B", g)
    a0 = next(a for a, _ in RW.month_bounds(cx) if len(RL.pool_of("CK", cx.D, cx.x, a)) >= RW.MIN_POOL)
    w = AR.walk2(cx, positions={a0})
    print("al_rule.walk2 на ctx(AM, Б) (месяц %s): ключи %s" % (pd.Timestamp(cx.x["d"].iloc[a0]).date(), sorted(w)[:4]))
    cli = bool(w) and not own      # AC-M18: проход — только walk2; обход (fit_month, walk_variant, am_walk) в модуле не допускается
    bad += [] if m23 and m21 and cli else ["AC-M23/M21/M18 не пойман"]
    return bad


def main(argv) -> int:
    cmds = {"--check-fixed": fixed, "--check-pit": pit, "--check-nest": nest, "--check-path": path}
    if not argv or any(a not in cmds for a in argv):
        print("usage: python3 -W ignore -m models_v2.s18.ac_world " + " | ".join(cmds))
        return 2
    bad = []
    for a in argv:
        b = cmds[a]()
        print("%s: %s" % (a, "ok" if not b else "FAIL " + "; ".join(b)))
        bad += b
    leak = G.leaked()
    val = [c for c in AC.CALLS if c[0] != "tune"]
    print("READ_LOG с rv: %s; вызовы шума: %s" % (leak or "нет", sorted({(c[0], c[2]) for c in AC.CALLS})))
    return 1 if bad or leak or val else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
