"""W12-AG, исправленная проверка `wag-pos-fix-1` (Ж-292; `W12/AG/AUDIT_ADMIT.md` разд. 7; задание `docs/zadaniya/2026-11-17_w12_agfix_zadanie.md`): проверки, настройка, замок, допуск.
Модуль мира — `wag_fix` (путь подменяется переменной `WAG_FIX_PATH` только для мутантов в копиях scratchpad). Прежние `wag_*` и `cm_layers` — без правки; прежний допуск `W12/AG/ADMIT.*` — только чтение.
- `--pre [имена]` (seeds dev 98010…98014): пять условий владельца c1…c5 и nest (обёртка = S-RCK на реальной RV, F и π побитно), iso, starts, scan, carry (sha кода прежних проверок = `ADMIT.json`), seeds.
- `--tune` (98300…98399, один раз до фиксации): ḡ на конечном F по 100 повторам (годность: ḡ > 0 и нижняя граница 90 % > 0, иначе СТОП), sd доли по 20 повторам -> число повторов проверочного набора; `FIX/TUNE.json`.
- `--time` (dev 98020…98022): время генерации и проходов, оценка `--admit`.
- `--lock-test` — замок и единственность допуска на копии `scratchpad/w12/agfix/lock`; боевые `FIX/ADMIT.*` не трогаются.
- `--admit` — один запуск координатора после фиксации: при `FIX/ADMIT.lock`/`ADMIT.json` — отказ; SPEC.json ≠ объявлению кода или sha SPEC ≠ TUNE.json — отказ; замок до первого расчёта; seeds 98500…98999.
Условия допуска (`wag_fix.SPEC["conditions"]`): A-NZ′, A-SH0′ (положительный мир), A-B8L′ (согласованный нулевой мир), A-F′, `--pre`.
- `--write-spec` — `FIX/SPEC.json` из `wag_fix.SPEC` один раз до настройки (повтор — отказ).
Запуск: OMP_NUM_THREADS=4 python3 -W ignore -m models_v2.s18.wag_fix_chk --write-spec | --pre [c1 … seeds] | --tune | --time | --lock-test | --admit"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import hashlib  # noqa: E402
import importlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _mod():
    p = os.environ.get("WAG_FIX_PATH")
    if p:
        s = importlib.util.spec_from_file_location("models_v2.s18.wag_fix", p)
        m = importlib.util.module_from_spec(s)
        sys.modules["models_v2.s18.wag_fix"] = m
        s.loader.exec_module(m)
        return m
    return importlib.import_module("models_v2.s18.wag_fix")


F = _mod()
from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import cm_layers as CL  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wag_chk as OLD  # noqa: E402
from models_v2.s18 import wag_model as WM  # noqa: E402
from models_v2.s18 import wag_syn as SY  # noqa: E402
from models_v2.s18 import wag_walk as W  # noqa: E402

ROOT = W.ROOT
AGD = ROOT / "docs/otchety/harj_struct/W12/AG"
OUTD = AGD / "FIX"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w12/agfix")
PRE_POS, PRE_NULL, PRE_SIMPLE, PRE_ISO, PRE_START = 98010, 98011, 98012, 98013, 98014
TIME_SEEDS = (98020, 98021, 98022)
LOCK_CFG = dict(pos=(98190,), null=(98191,), simple=(98192,), mech=1)
FILES = ["models_v2/s18/%s.py" % m for m in ("wag_fix", "wag_fix_chk", "wag_data", "wag_model", "wag_syn", "wag_walk", "wag_chk", "cm_layers")]
WORLD_FILES = [f for f in FILES if not f.endswith(("wag_fix_chk.py", "wag_chk.py"))]      # код мира и прохода: sha настройки = sha допуска
_REP: dict = {}


def _sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def snapshot(skip=()) -> dict:
    """sha реестров, S-RCK, K1, X1, W5-G, документов и прежнего допуска W12/AG и файлов FIX (кроме `skip`); выходы W12/AG не создаются."""
    fs = [REG.CKPT, REG.TRIALS, W.RCK, *W.K1_SRC, ROOT / "data/regen/harj_deep/E1/x1.parquet", ROOT / "data/regen/harj_x1/W5/w5g.parquet"]
    fs += [p for p in sorted(AGD.glob("*")) if p.is_file()] + [p for p in sorted(OUTD.glob("*")) if p.is_file() and p.name not in skip]
    out = {str(p): _sha(p) for p in fs}
    out["выходы W12/AG существуют"] = str(W.OUT.exists())
    return out


def shas(outd: Path = OUTD) -> dict:
    return {"files": {f: _sha(ROOT / f) for f in FILES}, "fix": {p.name: _sha(p) for p in sorted(outd.glob("*")) if p.is_file() and not p.name.startswith("ADMIT")},
            "closure": OLD.closure()}


def rep(world: str, seed: int, vars_=("ag1",)) -> dict:
    k = (world, seed, vars_)
    if k not in _REP:
        _REP[k] = F.run_rep(world, seed, vars_)
    return _REP[k]


def _eq(a, b, m=None) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return bool(np.array_equal(a, b) if m is None else np.array_equal(a[m], b[m]))


# ---------------------------------------------------------------- условие (1): причинность генерации и уровня мира

def _lead(y):
    return np.r_[y[1:], y[-1]]


def _lead_gen(c, z, kmax: int = 60) -> np.ndarray:
    """Мутант-самопроверка (AC-M2): Y следующей пары в состоянии дня d — фиксированное число шагов."""
    f = F.base()["F0"].copy()
    for _ in range(kmax):
        f = F.lay(_lead(f * z), c)["F"].to_numpy(float)
    return f


def c1() -> list:
    bad, c = [], F.c_star("pos")
    z = F.z_of(PRE_POS)
    ref = F.generate(c, z)
    d, tp = np.asarray(F.base()["d"]), F.base()["tp"]
    ms = YA.month_starts(pd.DatetimeIndex(d))
    rng = np.random.default_rng(PRE_START)
    ny = _eq(ref["Y"], ref["F"] * ref["z"])
    print("c1: Y = F*·Z побитно: %s; итераций %d" % (ny, ref["iters"]))
    bad += [] if ny else ["Y ≠ F*·Z"]
    for p in (ms[12], ms[36], ms[60], ms[84]):
        D, m = d[p], d <= d[p]
        for how in ("x7", "perm"):
            z2 = z.copy()
            z2[tp > D] = z2[tp > D] * 7.0 if how == "x7" else rng.permutation(z2[tp > D])
            g = F.generate(c, z2)
            ok = all(_eq(g[k], ref[k], m) for k in ("F", "pi", "beta")) and _eq(g["Y"], ref["Y"], tp <= D)      # Y пары дня D (t⁺ > D) испорчен намеренно
            print("c1: D = %s (%s): дней ≤ D %d; F*, π*, β* дней ≤ D и Y пар t⁺ ≤ D побитно равны: %s" % (pd.Timestamp(D).date(), how, int(m.sum()), ok), flush=True)
            bad += [] if ok else ["генерация: будущие Z меняют прошлое (D = %s, %s)" % (pd.Timestamp(D).date(), how)]
    D, m = d[ms[36]], d <= d[ms[36]]
    z2 = z.copy()
    z2[tp > D] *= 7.0
    caught = not _eq(_lead_gen(c, z), _lead_gen(c, z2), m)
    print("c1: самопроверка — мутант «Y следующей пары в состоянии дня d» (AC-M2): будущее меняет F до D: %s" % caught)
    bad += [] if caught else ["самопроверка AC-M2 не различает"]
    return bad + _c1_level(ref)


def _c1_level(ref: dict) -> list:
    """Уровень мира F⁰_w, π⁰_w и проход AG на переоценке D: порча Y пар t⁺ > D не меняет ничего на d ≤ D (боевые `frame_w`, `wag_walk.walk`)."""
    Y = ref["Y"]
    Fw = F.frame_w(Y)
    a = next(aa for aa, _ in W.refit_bounds(Fw) if Fw["d"][aa] >= pd.Timestamp("2023-01-01"))
    D, tp = Fw["d"][a], Fw["tp"]
    m = np.asarray(Fw["d"] <= D)
    Y2 = Y.copy()
    late = tp > np.datetime64(D)
    Y2[late] *= np.random.default_rng(PRE_START).uniform(0.2, 5.0, int(late.sum()))
    Fw2 = F.frame_w(Y2)
    lv = all(_eq(Fw[k], Fw2[k], m) for k in ("F0", "pi0", "beta0")) and _eq(Fw["T"]["lnF0"].numpy(), Fw2["T"]["lnF0"].numpy(), m)
    r1, r2 = W.walk(Fw, "ag1", positions=[a])[0][2], W.walk(Fw2, "ag1", positions=[a])[0][2]
    same = _eq(r1["a"], r2["a"]) and r1["lam"] == r2["lam"] and _eq(r1["G"], r2["G"]) and r1["dh"][0] == r2["dh"][0]
    print("c1: уровень мира: D = %s, целей t⁺ > D испорчено %d; F⁰_w, π⁰_w, β⁰_w дней ≤ D побитно: %s; a, λ* (%s), G, ΔH дня D побитно: %s" % (D.date(), int(late.sum()), lv, r1["lam"], same))
    return ([] if lv else ["уровень мира F⁰_w/π⁰_w зависит от будущих Y"]) + ([] if same else ["проход на D зависит от будущих Y"])


# ---------------------------------------------------------------- условие (2): неподвижная точка рабочей рекурсии

def c2() -> list:
    bad = []
    for world, sd in (("pos", PRE_POS), ("simple", PRE_SIMPLE), ("null", PRE_NULL)):
        c = F.c_star(world)
        g = F.generate(c, F.z_of(sd))
        nd = int((F.lay(g["Y"], c)["F"].to_numpy() != g["F"]).sum())
        print("c2: %s: итераций Пикара %d (≤ %d); 𝓛(Y, C*).F ≠ F*: %d из %d" % (world, g["iters"], F.KMAX, nd, len(c)), flush=True)
        bad += [] if nd == 0 and g["iters"] <= F.KMAX else ["%s: не неподвижная точка" % world]
    c, z = F.c_star("pos"), F.z_of(PRE_POS)
    f_old = SY.oracle(F.base(), SY.A_POS)                        # AC-M1: прежняя истина F⁰·e^{π⁰ΔH*} (архивные π⁰, β⁰)
    n1 = int((F.lay(f_old * z, c)["F"].to_numpy() != f_old).sum())
    try:
        F.generate(c, z, kmax=3)
        cut = False
    except SystemExit:
        cut = True
    print("c2: самопроверки AC-M1 — прежняя истина (архивные π⁰, β⁰): отличий %d из %d (поймана: %s); Пикар kmax = 3 — отказ: %s" % (n1, len(c), n1 > 0, cut))
    return bad + ([] if n1 > 0 and cut else ["самопроверка AC-M1"])


# ---------------------------------------------------------------- условие (3): одни даты, один Y, одни правила

def c3() -> list:
    r = rep("pos", PRE_POS)
    s, df, Fw, gen = F.series(r), r["dfs"]["ag1"], r["Fw"], r["gen"]
    Y, a, cr = s["Y"], s["act"], Fw["CR"]
    ind = {"F_e": F.lay(Y, cr), "F_AG": F.lay(Y, df["C"].to_numpy(float)), "F_star": F.lay(Y, F.c_star("pos"))}
    out = {"активные = active прохода, ≥ 2020-08-03, 1549": bool(_eq(df["active"], a) and a.sum() == 1549 and F.base()["d"][a].min() == F.ACT0),
           "один Y (кадр, выпуск, генератор, оценка)": _eq(Fw["x"]["rv"], gen["Y"]) and _eq(df["rv"], Y) and _eq(Y, gen["Y"]),
           "один код слоёв (wag_walk, wag_fix = cm_layers.layers)": W.CL.layers is CL.layers and F.CL.layers is CL.layers,
           "C выпуска = C_R·e^{ΔH}": _eq(df["C"], cr * np.exp(df["dH"].to_numpy())),
           "уровень кадра = 𝓛(Y, C_R) (numpy и тензоры)": _eq(Fw["F0"], ind["F_e"]["F"]) and _eq(Fw["pi0"], ind["F_e"]["pi"]) and _eq(Fw["T"]["lnF0"].numpy(), np.log(Fw["F0"]))
                                                         and _eq(Fw["T"]["pi0"].numpy(), Fw["pi0"])}
    for k, L in ind.items():
        out["ряд оценки %s = независимый 𝓛 побитно" % k] = _eq(s[k], L["F"])
    q = F.q_rep(r)
    out["QLIKE оценки = независимый пересчёт"] = all(q["q"][k] == SY.qlike(Y[a], ind[k]["F"].to_numpy()[a]) for k in ind)
    for k, v in out.items():
        print("c3: %s: %s" % (k, v))
    print("c3: QLIKE (dev %d): F_e %.6f, F_AG %.6f, F* %.6f, F_fr %.6f" % (PRE_POS, q["q"]["F_e"], q["q"]["F_AG"], q["q"]["F_star"], q["q"]["F_fr"]))
    return [k for k, v in out.items() if not v]


# ---------------------------------------------------------------- условие (4): ḡ на конечном F

def c4() -> list:
    r = rep("pos", PRE_POS)
    s, Fw = F.series(r), r["Fw"]
    Y, a = s["Y"], s["act"]
    g = F.g_rep(F.q_rep(r))
    go = F.g_only("pos", PRE_POS)
    g_ind = SY.qlike(Y[a], F.lay(Y, Fw["CR"])["F"].to_numpy()[a]) - SY.qlike(Y[a], F.lay(Y, F.c_star("pos"))["F"].to_numpy()[a])
    dh = F.dh_star(SY.A_POS)
    g_fr = SY.qlike(Y[a], Fw["F0"][a]) - SY.qlike(Y[a], (Fw["F0"] * np.exp(Fw["pi0"] * dh))[a])
    g_old = SY.qlike(Y[a], F.base()["F0"][a]) - SY.qlike(Y[a], SY.oracle(F.base(), SY.A_POS)[a])
    e0 = F.e_of(s["F_star"], s["F_star"], a)
    out = {"ḡ_r = q(F_e) − q(F*) независимо (конечный F)": g == g_ind, "g_only (настройка) = q_rep (допуск)": g == F.g_rep(go), "e(F*) = 0 точно": e0 == 0.0,
           "уровень F_fr отличим от конечного": abs(g_fr - g) > 1e-6, "архивный уровень отличим от конечного": abs(g_old - g) > 1e-6}
    print("c4: ḡ_r конечный F %.6f; уровень F_fr (π⁰_w, β⁰_w заморожены) %.6f; архивный (прежний допуск) %.6f; e(F*) %.1e" % (g, g_fr, g_old, e0))
    for k, v in out.items():
        print("c4: %s: %s" % (k, v))
    return [k for k, v in out.items() if not v]


# ---------------------------------------------------------------- условие (5): формула доли и правило усреднения до запуска

def _fake(qe, qa, qst) -> dict:
    return dict(q={"F_e": qe, "F_AG": qa, "F_star": qst}, sd_ratio=0.5)


def c5(outd: Path = OUTD) -> list:
    bad, p = [], outd / "SPEC.json"
    if not p.exists():
        return ["нет %s" % p.name]
    same = json.loads(p.read_text(encoding="utf-8")) == json.loads(json.dumps(F.SPEC, ensure_ascii=False))
    print("c5: %s sha256 %s; = объявлению кода (wag_fix.SPEC): %s" % (p.name, _sha(p)[:16], same))
    bad += [] if same else ["SPEC.json ≠ wag_fix.SPEC"]
    qs = [_fake(0.13, 0.128, 0.125), _fake(0.14, 0.139, 0.137)]
    r = F.nz(qs, 0.003)
    per = float(np.mean([(q["q"]["F_e"] - q["q"]["F_AG"]) / (q["q"]["F_e"] - q["q"]["F_star"]) for q in qs]))
    own = (0.135 - 0.1335) / 0.004
    ok = abs(r["share"] - 0.5) <= 1e-12 and abs(per - r["share"]) > 1e-3 and abs(own - r["share"]) > 1e-3
    print("c5: известный ответ: q̄_e 0,135, q̄_AG 0,1335, ḡ ключа 0,003 -> доля %.12f (ожидается 0,5); знаменатель по повтору дал бы %.4f, знаменатель проверочного набора — %.4f: различимы %s" % (r["share"], per, own, ok))
    bad += [] if ok else ["формула доли / знаменатель"]
    tp = outd / "TUNE.json"
    if tp.exists():
        t = json.loads(tp.read_text(encoding="utf-8"))
        st = t.get("spec_sha256") == _sha(p)
        print("c5: TUNE.json: sha SPEC в ключе = текущему %s; ḡ ключа %.6f" % (st, t["g_bar"]))
        bad += [] if st else ["sha SPEC ≠ TUNE.json"]
    else:
        print("c5: TUNE.json ещё нет (сверка sha SPEC с ключом — в --admit)")
    return bad


# ---------------------------------------------------------------- прочие проверки

def k_nest() -> list:
    """Обёртка — тождество на реальных данных: 𝓛(RV_реал, C_R) = сохранённый S-RCK (F и π побитно). Пересчёт сохранённого ряда, новых рядов нет."""
    x = W._base()[0].copy()
    x["rv"] = W.real_rv()
    lay = CL.layers(x, F.base()["CR"], F.base()["gap"])
    rck = pd.read_parquet(W.RCK, columns=["F", "pi"])
    okf, okp = _eq(lay["F"], rck["F"]), _eq(lay["pi"], rck["pi"])
    print("nest: 𝓛(RV_реал, C_R): F = S-RCK побитно %s, π = S-RCK побитно %s (max |Δπ| %.1e)" % (okf, okp, float(np.max(np.abs(lay["pi"].to_numpy() - rck["pi"].to_numpy())))))
    return [] if okf and okp else ["обёртка не тождественна на реальных данных"]


def k_iso() -> list:
    """rv окна в кэше `wag_walk` — NaN против реальной RV: генерация, уровень мира, проход и оценка побитно одинаковы."""
    q1 = F.q_rep(F.run_rep("pos", PRE_ISO))
    base = W._C["base"]
    x = base[0].copy()
    x["rv"] = W.real_rv()
    W._C["base"] = (x,) + base[1:]
    F._C.clear()
    try:
        q2 = F.q_rep(F.run_rep("pos", PRE_ISO))
    finally:
        W._C["base"] = base
        F._C.clear()
    ok = json.dumps(q1, sort_keys=True) == json.dumps(q2, sort_keys=True)
    print("iso: яд-сверка (rv окна = NaN против реальной RV): оценка повтора побитно одинакова %s (QLIKE F_e %.6f)" % (ok, q1["q"]["F_e"]))
    return [] if ok else ["мир зависит от реальной RV"]


def k_starts() -> list:
    r = rep("pos", PRE_POS)
    Fw = r["Fw"]
    sub = WM.Sub(Fw["T"], W.pool(Fw, len(Fw["d"]) - 1), Fw["T"]["Z"]["main"])
    a0, r0 = WM.fit(sub, Fw["Yt"], 1e-3)
    rng = np.random.default_rng(PRE_START)
    out = [(r1.fun - r0.fun, float(np.max(np.abs(a1 - a0)))) for a1, r1 in (WM.fit(sub, Fw["Yt"], 1e-3, start=rng.normal(0, 0.5, WM.NA)) for _ in range(3))]
    print("starts: уровень мира, последний пул: старт 0 — цель %.8f, итераций %d, %s; случайные старты: Δцели %s, max|Δa| %s"
          % (r0.fun, r0.nit, r0.message, ["%.1e" % o[0] for o in out], ["%.1e" % o[1] for o in out]))
    return [] if all(o[0] >= -1e-8 for o in out) and r0.success else ["старт 0 не достиг минимума случайных стартов или не сошёлся"]


def k_carry() -> list:
    """Прежние проверки кода и данных (rv, nest S-RCK, mask, feat, grad, causal, decide; `CARRY.md`) сохраняют силу, если код и данные побитно те же, что в `W12/AG/ADMIT.json`."""
    old = json.loads((AGD / "ADMIT.json").read_text(encoding="utf-8"))["sha256"]
    ref = {**old["files"], **old["closure"]}
    diff = sorted(k for k, v in ref.items() if _sha(ROOT / k) != v)
    print("carry: файлов в sha прежнего допуска %d; расходятся с текущим деревом: %d %s" % (len(ref), len(diff), diff[:5]))
    return ["sha прежнего допуска: %s" % d for d in diff]


def k_seeds() -> list:
    bad = []
    for sd, what in ((98500, "проверочный без флага"), (98999, "проверочный без флага"), (63100, "прежний допуск"), (73200, "прежняя разработка"), (98450, "вне наборов")):
        try:
            F.z_of(sd)
            bad.append("z_of(%d) не отказал (%s)" % (sd, what))
        except SystemExit as e:
            print("seeds: z_of(%d) — %s: отказ (%s)" % (sd, what, str(e)[:60]))
    v = [c for c in F.CALLS if c[0] == "valid"]
    print("seeds: вызовов шума в процессе %d; из проверочного набора: %d" % (len(F.CALLS), len(v)))
    return bad + (["вызов проверочного набора: %s" % v[:3]] if v else [])


CHECKS = dict(c1=c1, c2=c2, c3=c3, c4=c4, c5=c5, nest=k_nest, iso=k_iso, starts=k_starts, scan=OLD.k_scan, carry=k_carry, seeds=k_seeds)


def _pre(names=None) -> dict:
    out = {}
    for k in names or CHECKS:
        t0 = time.time()
        try:
            b = CHECKS[k]()
        except SystemExit as e:
            b = ["исключение: %s" % e]
        out[k] = b
        print("%s: %s (%.1f с)" % (k, "ok" if not b else "FAIL " + "; ".join(b), time.time() - t0), flush=True)
    return out


# ---------------------------------------------------------------- настройка (98300…98399, один раз до фиксации)

def _spec_ok(sp: Path) -> bool:
    return sp.exists() and json.loads(sp.read_text(encoding="utf-8")) == json.loads(json.dumps(F.SPEC, ensure_ascii=False))


def _tune_reps(ts: dict) -> tuple:
    gs, qs = [], []
    for i, sd in enumerate(range(ts["seeds"][0], ts["seeds"][0] + ts["g_reps"])):
        t0 = time.time()
        q = F.q_rep(F.run_rep("pos", sd)) if i < ts["share_reps"] else F.g_only("pos", sd)
        qs += [q] if i < ts["share_reps"] else []
        gs.append(dict(seed=sd, g=F.g_rep(q), q_e=q["q"]["F_e"], q_star=q["q"]["F_star"], iters=q["iters"]))
        print("tune %d: ḡ_r %.6f, итераций %d%s; %.0f с" % (sd, gs[-1]["g"], q["iters"], ", q_AG %.6f" % q["q"]["F_AG"] if "F_AG" in q["q"] else "", time.time() - t0), flush=True)
    return gs, qs


def tune(outd: Path = OUTD) -> int:
    """ḡ на конечном F (годность) и число повторов положительного мира проверочного набора по sd доли (`SPEC["tune"]`). Повтор — отказ."""
    tp, sp = outd / "TUNE.json", outd / "SPEC.json"
    if tp.exists():
        raise SystemExit("%s есть — настройка одна, повтор отказан" % tp.name)
    if not _spec_ok(sp):
        raise SystemExit("SPEC.json нет или ≠ wag_fix.SPEC — настройка отказана до расчёта")
    ts, th = F.SPEC["tune"], F.SPEC["thresholds"]
    before, t0 = snapshot((tp.name,)), time.time()
    gs, qs = _tune_reps(ts)
    g = np.array([x["g"] for x in gs])
    g_bar, lo = float(g.mean()), F.lower90(g)
    go = bool(g_bar > 0 and lo > 0)
    sh = np.array([(q["q"]["F_e"] - q["q"]["F_AG"]) / g_bar for q in qs])
    sd_sh = float(sh.std(ddof=1))
    R = int(min(th["R_MAX"], max(th["R_MIN"], math.ceil((sd_sh / th["SD_TARGET"]) ** 2))))
    fin = all(q["fin"] and q["act_eq"] for q in qs)
    ro = snapshot((tp.name,)) == before
    key = hashlib.sha256(json.dumps([_sha(sp), OLD.closure(), ts["seeds"]], sort_keys=True).encode()).hexdigest()
    rec = {"v": "wag-fix-tune-1", "time_local": _now(), "ok": go and fin and ro, "go": go, "fin": fin, "read_only": ro, "spec_sha256": _sha(sp), "key": key,
           "g_bar": g_bar, "g_sd": float(g.std(ddof=1)), "g_lower90": lo, "g_reps": len(g), "g_bar_pct_of_q_e": 100 * g_bar / float(np.mean([x["q_e"] for x in gs])),
           "per_seed": gs, "share_reps": len(sh), "share_r": [round(float(x), 6) for x in sh], "share_mean_tune_diag": float(sh.mean()), "sd_share": sd_sh, "R_pos": R,
           "valid": _seeds(cfg_from({"R_pos": R})), "secs": time.time() - t0, "sha256": shas(outd)}
    (outd / "TUNE.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("tune: ḡ %.6f (%.2f %% от q̄_e), sd %.6f, нижняя граница 90 %% %.6f -> годность %s; sd доли по %d повторам %.4f -> R_pos %d; %.0f с; только чтение %s"
          % (g_bar, rec["g_bar_pct_of_q_e"], rec["g_sd"], lo, go, len(sh), sd_sh, R, rec["secs"], ro))
    if not go:
        print("СТОП: доступный эффект на конечном F не подтверждён — мир негоден; сигнал не усиливается (решение координатора)")
    print("tune: %s; записан %s" % ("ok" if rec["ok"] else "FAIL", tp.name))
    return 0 if rec["ok"] else 1


# ---------------------------------------------------------------- допуск

def cfg_from(t: dict) -> dict:
    v = F.SPEC["valid"]
    return dict(pos=tuple(range(98500, 98500 + int(t["R_pos"]))), null=tuple(range(v["null"][0], v["null"][1] + 1)), simple=tuple(range(v["simple"][0], v["simple"][1] + 1)),
                mech=int(v["mech_reps"]))


def _seeds(cfg: dict) -> dict:
    return {k: ([v[0], v[-1]] if k != "mech" else v) for k, v in cfg.items()}


def _pos(cfg: dict, g_bar: float) -> tuple:
    qs, bad = [], []
    for i, sd in enumerate(cfg["pos"]):
        t0 = time.time()
        q = F.q_rep(F.run_rep("pos", sd, ("ag1", "agp", "ago") if i < cfg["mech"] else ("ag1",)))
        qs.append(q)
        bad += [] if q["fin"] and q["act_eq"] else ["A-F′/даты: pos %d" % sd]
        print("  pos %d: q_e %.6f, q_AG %.6f, q* %.6f, sd-доля %.3f, итераций %d; %.0f с" % (sd, q["q"]["F_e"], q["q"]["F_AG"], q["q"]["F_star"], q["sd_ratio"], q["iters"], time.time() - t0), flush=True)
    r = F.nz(qs, g_bar)
    m = qs[: cfg["mech"]]
    me = [q["q"]["F_e"] for q in m]
    r["mech"] = {v: F.share(me, [q["q"]["F_" + v] for q in m], g_bar) for v in ("ag1", "agp", "ago") if all("F_" + v in q["q"] for q in m)} if m else {}
    ee, ea = np.mean([q["e"]["F_e"] for q in qs]), np.mean([q["e"]["F_AG"] for q in qs])
    r.update(share_valid_den=(r["q_e"] - r["q_AG"]) / r["g_bar_valid"], share_e=float((ee - ea) / ee), share_fr=F.share([q["q"]["F_e"] for q in qs], [q["q"]["F_fr"] for q in qs], g_bar),
             r2_shape=float(np.mean([q["r2_shape"] for q in qs])), r2_shape_min=float(np.min([q["r2_shape"] for q in qs])), better=int(sum(q["q"]["F_AG"] < q["q"]["F_e"] for q in qs)),
             per_seed=[dict(seed=q["seed"], q=q["q"], e=q["e"], sd_ratio=q["sd_ratio"], r2_shape=q["r2_shape"], iters=q["iters"], months_a=q["months_a"]) for q in qs])
    print("A-NZ′: доля %.4f (≥ %.2f), q̄_AG %.6f < q̄_e %.6f: %s; A-SH0′: min sd-доля %.3f (≥ %.2f): %s; диагностика: доля со знаменателем проверочного набора %.3f, по e %.3f, F_fr %.3f, "
          "R²_shape %.3f, лучше F_e %d из %d, A-MECH %s" % (r["share"], F.NZ_MIN, r["q_AG"], r["q_e"], r["nz_ok"], r["sd_ratio_min"], F.SD_MIN, r["sh0_ok"], r["share_valid_den"], r["share_e"],
                                                         r["share_fr"], r["r2_shape"], r["better"], r["n"], {k: round(v, 3) for k, v in r["mech"].items()}), flush=True)
    bad += [] if r["nz_ok"] else ["A-NZ′: доля %.3f < %.2f или не лучше F_e" % (r["share"], F.NZ_MIN)]
    bad += [] if r["sh0_ok"] else ["A-SH0′: min sd-доля %.3f < %.2f" % (r["sd_ratio_min"], F.SD_MIN)]
    return bad, r


def _null(cfg: dict) -> tuple:
    qs, bad = [], []
    for sd in cfg["null"]:
        q = F.q_rep(F.run_rep("null", sd))
        qs.append(q)
        bad += [] if q["fin"] and q["act_eq"] and q["q"]["F_e"] == q["q"]["F_star"] else ["A-F′/даты/F_e ≠ F*: null %d" % sd]
        print("  null′ %d: c_L %.3f %%, c_fr %.3f %%, месяцев с a ≠ 0: %d" % (sd, q["c_L"], q["c_fr"], q["months_a"]), flush=True)
    cl, cf = np.array([q["c_L"] for q in qs]), np.array([q["c_fr"] for q in qs])
    r = dict(b8L=float(cl.mean()), sdL=float(cl.std(ddof=1)) if len(cl) > 1 else float("nan"), b8_lit5=float(cf[:5].mean()), b8_lit=float(cf.mean()), per_seed_L=[round(float(x), 6) for x in cl],
             per_seed_fr=[round(float(x), 6) for x in cf], n=len(qs))
    print("A-B8L′ (согласованный нулевой мир, выпуск к F_e = F*): %.3f %% (≤ %.2f) по %d; диагностика B8 буквально (F_fr к F⁰_w): первые 5 %.3f %%, все %.3f %%"
          % (r["b8L"], F.B8_MAX, r["n"], r["b8_lit5"], r["b8_lit"]), flush=True)
    return bad + ([] if r["b8L"] <= F.B8_MAX else ["A-B8L′: %.3f %% > %.2f %%" % (r["b8L"], F.B8_MAX)]), r


def _simple(cfg: dict) -> tuple:
    qs = [F.q_rep(F.run_rep("simple", sd, ("ag1", "agp"))) for sd in cfg["simple"]]
    qe = [q["q"]["F_e"] for q in qs]
    gs = float(np.mean(qe) - np.mean([q["q"]["F_star"] for q in qs]))
    r = dict(g_bar_own=gs, share={v: F.share(qe, [q["q"]["F_" + v] for q in qs], gs) for v in ("ag1", "agp")}, n=len(qs))
    print("A-SIMPLE′ (диагностика, позиционный мир, знаменатель — свой ḡ): %s" % {k: round(v, 3) for k, v in r["share"].items()}, flush=True)
    return ([] if all(q["fin"] and q["act_eq"] for q in qs) else ["A-F′/даты: simple"]), r


def syn(cfg: dict, g_bar: float) -> tuple:
    res, t0 = {}, time.time()
    b1, res["pos"] = _pos(cfg, g_bar)
    b2, res["null"] = _null(cfg)
    b3, res["simple"] = _simple(cfg)
    res["secs"] = time.time() - t0
    print("синтетика: %.0f с" % res["secs"])
    return b1 + b2 + b3, res


def admit(outd: Path = OUTD, cfg=None, pre=None) -> int:
    out, lock, sp, tp = outd / "ADMIT.json", outd / "ADMIT.lock", outd / "SPEC.json", outd / "TUNE.json"
    if out.exists() or lock.exists():
        raise SystemExit("%s или %s уже есть — допуск один, повторный запуск отказан до расчёта" % (out.name, lock.name))
    if not tp.exists() or not _spec_ok(sp):
        raise SystemExit("нет TUNE.json или SPEC.json ≠ wag_fix.SPEC — отказ до расчёта")
    t = json.loads(tp.read_text(encoding="utf-8"))
    if t.get("spec_sha256") != _sha(sp) or not t.get("ok"):
        raise SystemExit("sha SPEC.json ≠ ключу TUNE.json или настройка не годна — отказ до расчёта, замок не пишется")
    moved = [f for f in WORLD_FILES if t.get("sha256", {}).get("files", {}).get(f) != _sha(ROOT / f)]
    if moved:
        raise SystemExit("код мира изменён после настройки (%s) — отказ до расчёта, замок не пишется" % moved)
    if pre is None and not OLD.connected():
        raise SystemExit("W12/AG не подключена в таблице волн — допуск отказан до расчёта, замок не пишется")
    cfg = cfg or cfg_from(t)
    (outd / "ADMIT.lock").write_text(json.dumps({"v": "wag-fix-lock-1", "time_local": _now(), "seeds": _seeds(cfg), "spec_sha256": _sha(sp), "tune_sha256": _sha(tp), "g_bar": t["g_bar"], "sha256": shas(outd)},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("замок %s записан до расчёта; seeds %s; ḡ ключа %.6f" % (lock.name, _seeds(cfg), t["g_bar"]))
    skip = (out.name, lock.name)
    before = snapshot(skip)
    bad = (pre or _pre)()
    F.set_valid_flag(True)
    try:
        b, res = syn(cfg, float(t["g_bar"]))
    finally:
        F.set_valid_flag(False)
    bad["syn"] = b
    ro = snapshot(skip) == before
    ok = ro and not any(bad.values())
    rec = {"v": "wag-fix-admit-1", "time_local": _now(), "admitted": ok, "fail": {k: x for k, x in bad.items() if x}, "read_only": ro, "spec_sha256": _sha(sp), "tune_sha256": _sha(tp),
           "sha256": shas(outd), "seeds": _seeds(cfg), "noise_calls": len(F.CALLS), "result": res}
    (outd / "ADMIT.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("только чтение до и после равны: %s; записан %s" % (ro, out.name))
    print("admit: %s" % ("ok" if ok else "FAIL " + ", ".join(k for k, x in bad.items() if x)))
    return 0 if ok else 1


# ---------------------------------------------------------------- замок на копии, время

def _stub(d: Path, spec_sha=None, ok: bool = True, code_moved: bool = False) -> None:
    for p in d.glob("*"):
        p.unlink()
    (d / "SPEC.json").write_text(json.dumps(F.SPEC, ensure_ascii=False, indent=1), encoding="utf-8")
    fs = {f: ("0" * 64 if code_moved and f.endswith("wag_fix.py") else _sha(ROOT / f)) for f in FILES}
    (d / "TUNE.json").write_text(json.dumps({"v": "wag-fix-tune-1", "lock_test": True, "ok": ok, "spec_sha256": spec_sha or _sha(d / "SPEC.json"), "g_bar": 0.005, "R_pos": 1,
                                                 "sha256": {"files": fs}}), encoding="utf-8")


def _refused(d: Path, what: str, bad: list, cfg=None) -> None:
    try:
        admit(d, cfg or LOCK_CFG, pre=lambda: bad.append("расчёт начат: %s" % what) or {})
        bad.append("не отказано: %s" % what)
    except SystemExit as e:
        print("lock-test: %s — отказ до расчёта: %s" % (what, str(e)[:90]))


def lock_test() -> list:
    d = SCR / "lock"
    d.mkdir(parents=True, exist_ok=True)
    _stub(d)
    out, lock, bad, order = d / "ADMIT.json", d / "ADMIT.lock", [], []
    rc = admit(d, LOCK_CFG, pre=lambda: order.append(lock.exists()) or {})
    rec, lk = json.loads(out.read_text(encoding="utf-8")), json.loads(lock.read_text(encoding="utf-8"))
    bad += [] if order == [True] else ["замок не существовал к началу расчёта"]
    bad += [] if lk["v"] == "wag-fix-lock-1" and lk["seeds"]["pos"] == [98190, 98190] and "closure" in lk["sha256"] and lk["spec_sha256"] == _sha(d / "SPEC.json") else ["содержимое замка"]
    bad += [] if rec["v"] == "wag-fix-admit-1" and "pos" in rec["result"] and lock.stat().st_mtime <= out.stat().st_mtime else ["содержимое результата или порядок записи"]
    _refused(d, "повтор при существующих замке и результате", bad)
    out.unlink()
    _refused(d, "повтор при существующем замке", bad)
    bad += [] if not out.exists() else ["повтор записал результат"]
    _stub(d)

    def boom():
        raise RuntimeError("исключение в середине допуска (подложено)")
    try:
        admit(d, LOCK_CFG, pre=boom)
    except RuntimeError:
        pass
    bad += [] if lock.exists() and not out.exists() else ["исключение в середине: замок снят или записан результат"]
    _refused(d, "повтор после исключения в середине", bad)
    _stub(d, spec_sha="0" * 64)
    _refused(d, "sha SPEC ≠ ключу TUNE", bad)
    bad += [] if not lock.exists() else ["замок записан при несовпадении sha"]
    _stub(d, ok=False)
    _refused(d, "настройка не годна", bad)
    _stub(d, code_moved=True)
    _refused(d, "код мира изменён после настройки", bad)
    (d / "SPEC.json").write_text(json.dumps(dict(F.SPEC, share="другая формула"), ensure_ascii=False), encoding="utf-8")
    _refused(d, "SPEC.json ≠ объявлению кода", bad)
    battle = (OUTD / "ADMIT.json").exists() or (OUTD / "ADMIT.lock").exists()
    print("lock-test: первый допуск на копии rc %d; замок до расчёта %s; боевые FIX/ADMIT.* существуют: %s" % (rc, order == [True], battle))
    return bad + (["боевой FIX/ADMIT.* существует"] if battle else [])


def time_est() -> list:
    t, c = {}, F.c_star("pos")
    t0 = time.time()
    g = F.generate(c, F.z_of(TIME_SEEDS[0]))
    t["gen_pos"], t0 = time.time() - t0, time.time()
    Fw = F.frame_w(g["Y"])
    t["frame_w"] = time.time() - t0
    for v in ("ag1", "agp", "ago"):
        t0 = time.time()
        W.assemble(Fw, v, W.walk(Fw, v), layers=True)
        t["walk_" + v] = time.time() - t0
    t0 = time.time()
    F.q_rep(F.run_rep("null", TIME_SEEDS[1]))
    t["null_rep"] = time.time() - t0
    unit = dict(pos=t["gen_pos"] + t["frame_w"] + t["walk_ag1"], mech=t["walk_agp"] + t["walk_ago"], null=t["null_rep"], simple=t["gen_pos"] + t["frame_w"] + t["walk_ag1"] + t["walk_agp"])
    tp = OUTD / "TUNE.json"
    Rs = [json.loads(tp.read_text(encoding="utf-8"))["R_pos"]] if tp.exists() else [F.SPEC["thresholds"]["R_MIN"], F.SPEC["thresholds"]["R_MAX"]]
    v = F.SPEC["valid"]
    nn, ns = v["null"][1] - v["null"][0] + 1, v["simple"][1] - v["simple"][0] + 1
    print("time: замер (с): %s" % {k: round(x, 1) for k, x in t.items()})
    for R in Rs:
        tot = R * unit["pos"] + v["mech_reps"] * unit["mech"] + nn * unit["null"] + ns * unit["simple"]
        print("time: --admit без --pre при R_pos = %d: %d pos × %.0f + %d × %.0f (A-MECH) + %d null × %.0f + %d simple × %.0f = %.0f с (%.0f мин)"
              % (R, R, unit["pos"], v["mech_reps"], unit["mech"], nn, unit["null"], ns, unit["simple"], tot, tot / 60))
    return []


def write_spec(outd: Path = OUTD) -> int:
    """Объявление формулы доли, усреднения, знаменателя, условий и seeds (`wag_fix.SPEC`) — один раз, до настройки."""
    if (outd / "SPEC.json").exists():
        raise SystemExit("SPEC.json есть — объявление пишется один раз до настройки")
    (outd / "SPEC.json").write_text(json.dumps(F.SPEC, ensure_ascii=False, indent=1), encoding="utf-8")
    print("write-spec: записан SPEC.json, sha256 %s, %s" % (_sha(outd / "SPEC.json"), _now()))
    return 0


def main(argv) -> int:
    mode = next((m for m in ("pre", "tune", "time", "lock-test", "admit", "write-spec") if "--" + m in argv), None)
    if mode is None:
        print(__doc__)
        return 2
    if mode == "admit":
        return admit(OUTD)
    if mode == "tune":
        return tune(OUTD)
    if mode == "write-spec":
        return write_spec(OUTD)
    before = snapshot()
    if mode == "pre":
        bad = _pre([a for a in argv if a in CHECKS] or None)
    elif mode == "time":
        bad = {"time": time_est()}
    else:
        bad = {"lock": lock_test()}
    ro = snapshot() == before
    ok = ro and not any(bad.values())
    print("только чтение (sha реестров, S-RCK, K1, X1, W5-G, документов и прежнего допуска W12/AG, файлов FIX) до и после равны: %s" % ro)
    print("%s: %s" % (mode, "ok" if ok else "FAIL " + ", ".join(k for k, b in bad.items() if b)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
