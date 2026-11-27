"""T1 цикл 2: проверки разработчика (GATES_C2). python3 -m models_v2.gl3v.t1c2.c2_check [--g1] [--scope] [--qlike] [--bns] [--k6e] [--pit] [--const] [--k1] [--md5 снимок|сверка]"""
from __future__ import annotations

import ast
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t1 import engine, fit
from models_v2.gl3v.t1c2 import c2_bns, c2_engine, c2_feat, c2_fit, c2_spec as S

C1_B0 = "T1-C1-CH-C2-K1+K5a"
C1_K0 = "T1-C1-K0"


def g1() -> bool:
    """G1: B0 (cfg К1+К5a) и К0 цикла 2 = ряды цикла 1 побайтно (f, lnf) по ключам (дата, бумага)."""
    ok = True
    for name, cfg, c1 in (("B0", S.B0, C1_B0), ("K0", S.REF["K0"], C1_K0)):
        for h in (1, 5, 22):
            a = c2_engine.forecast(cfg, h)
            b = pd.read_parquet(engine.OUT / f"{c1}_h{h}.parquet")
            m = a.merge(b, on=["date", "ticker"], suffixes=("", "_c1"), validate="one_to_one")
            same = len(m) == len(a) == len(b) and np.array_equal(m["f"], m["f_c1"]) and np.array_equal(m["lnf"], m["lnf_c1"])
            ok &= bool(same)
            print(f"g1 {name} h={h}: строк {len(a)}/{len(b)}, побайтно={same}, max|Δf|={np.abs(m['f'] - m['f_c1']).max():.3e}")
    print("g1:", "ok" if ok else "FAIL")
    return ok


_SCOPE_ARG = {"forecast": 2, "base_forecast": 2, "shares": 0, "panel": 0}  # имя вызова → позиция аргумента scope


def _call_scope_problems(tree: ast.AST, name: str) -> list:
    """Вызовы forecast/base_forecast/shares/panel: scope — только «dev» (литерал, умолчание или имя с умолчанием «dev»)."""
    funcs = [f for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))]
    owner = {id(c): f for f in funcs for c in ast.walk(f) if isinstance(c, ast.Call)}  # внутренняя функция перекрывает внешнюю
    out = []
    for c in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        fn = c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", "")
        if fn not in _SCOPE_ARG:
            continue
        i = _SCOPE_ARG[fn]
        arg = next((k.value for k in c.keywords if k.arg == "scope"), c.args[i] if len(c.args) > i else None)
        if arg is None and fn != "panel":
            continue  # умолчание функции движка проверяется ниже
        if isinstance(arg, ast.Constant) and arg.value == "dev":
            continue
        f = owner.get(id(c))
        dflt = {a.arg: d for a, d in zip(f.args.args[-len(f.args.defaults):], f.args.defaults)} if f and f.args.defaults else {}
        ok_name = isinstance(arg, ast.Name) and isinstance(dflt.get(arg.id), ast.Constant) and dflt[arg.id].value == "dev"
        if not ok_name:
            out.append(f"{name}:{c.lineno}: {fn}(scope не «dev»)")
    return out


def scope_static(sources: dict) -> list:
    """Статический смысл G4 по {имя файла: текст}: код цикла 2 считает только dev; «full» допустим лишь в assert допустимых значений
    движка (его вызывает только упрощение U, цикл «U»); умолчание scope у каждой функции — «dev»."""
    probs = []
    for name, text in sources.items():
        if ("walkforward_" + "2022") in text:
            probs.append(f"{name}: walkforward_2022")
        tree = ast.parse(text)
        in_assert = {id(n) for a in ast.walk(tree) if isinstance(a, ast.Assert) for n in ast.walk(a)}
        probs += [f"{name}:{n.lineno}: «full» вне assert" for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "full" and id(n) not in in_assert]
        for f in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            d = dict(zip([a.arg for a in f.args.args][-len(f.args.defaults):], f.args.defaults)) if f.args.defaults else {}
            if "scope" in d and not (isinstance(d["scope"], ast.Constant) and d["scope"].value == "dev"):
                probs.append(f"{name}:{f.lineno}: {f.name}: умолчание scope не «dev»")
        probs += _call_scope_problems(tree, name)
    return probs


def scope() -> bool:
    """G4: dev-панель без дат/t⁺ >= 2022; бары M10 обрезаны <= 2021-12-31; ряды цикла 2 без дат >= 2022; код цикла 2 — только dev
    (full — лишь у упрощения U: в реестре scope «full» только у цикла «U», dev-строки цикла 2 — только dev)."""
    from models_v2.gl3v.common import reestr
    data.assert_scope(engine.panel("dev"), "dev")
    d = c2_bns.daily("SBER")
    ok = bool(d["date"].max() <= pd.Timestamp("2021-12-31"))
    for f in sorted(engine.OUT.glob("T1-C2-*_h*.parquet")):
        x = pd.read_parquet(f)
        ok &= bool(x["date"].max() <= pd.Timestamp("2021-12-31") and x["t_plus"].max() <= pd.Timestamp("2021-12-31"))
    here = Path(__file__).parent
    probs = scope_static({p.name: p.read_text() for p in sorted(here.glob("*.py")) if p.name != "c2_check.py"})
    rows = reestr.read()
    probs += [f"реестр: {r['id']} h{r['h']} scope={r['scope']} у цикла 2 (допустим только dev)" for r in rows if r["team"] == "T1" and r["cycle"] == "2" and r["scope"] != "dev"]
    for p in probs:
        print("scope:", p)
    ok &= not probs
    print("scope:", "ok" if ok else "FAIL")
    return ok


def qlike() -> bool:
    """G6: известный ответ QLIKE-оценщика на синтетике ln F = Zθ + ε, ε ~ N(0, s²): свободный член = МНК + s²/2, градиент 0, потеря ≤ МНК."""
    rng = np.random.default_rng(20261126)
    n, s = 40000, 0.5
    X = rng.normal(size=(n, 3))
    tk = rng.choice(np.array(["A", "B", "C", "D"]), n)
    ic = {"A": -1.0, "B": 0.0, "C": 0.5, "D": 1.0}
    y = X @ np.array([0.5, -0.3, 0.2]) + np.array([ic[t] for t in tk]) + rng.normal(0, s, n)
    mo = fit.fit(X, y, tk, "fe")
    mq = c2_fit.fit_qlike(X, y, tk)
    d = np.array([mq["t"][t][1] - mo["t"][t][1] for t in "ABCD"])
    slopes = float(np.abs(mq["t"]["A"][0] - mo["t"]["A"][0]).max())
    Z, *_ = c2_fit.design(X, tk)
    th0 = np.linalg.lstsq(Z, y, rcond=None)[0]
    lq, lo = c2_fit.loss(Z, y, c2_fit.qlike_newton(Z, y, th0)[0]), c2_fit.loss(Z, y, th0)
    r = {"сдвиг свободного члена ≈ s²/2 (±0,02)": bool(np.all(np.abs(d - s * s / 2) < 0.02)), "наклоны ≈ МНК (±0,02)": slopes < 0.02,
         "потеря QLIKE ≤ потери МНК": lq <= lo + 1e-12, "градиент ≈ 0": mq["gnorm"] < 1e-7}
    print(r, f"сдвиги {np.round(d, 4)}, s²/2 = {s * s / 2}")
    print("qlike:", "ok" if all(r.values()) else "FAIL")
    return all(r.values())


def bns() -> bool:
    """G7: ratio-тест на синтетике: без скачков доля ложных ≤ 3α; скачок 20σ в одном баре обнаруживается, доля s ≈ J²/RV (±0,1)."""
    rng = np.random.default_rng(20261127)
    fp = sum(c2_bns.day_stats(rng.normal(0, 1e-3, 70))[3] > c2_bns.Z_CRIT for _ in range(20000)) / 20000
    hit, shr = 0, []
    for _ in range(500):
        r = rng.normal(0, 1e-3, 70)
        r[rng.integers(5, 65)] = 0.02
        rv, bv, tp, z = c2_bns.day_stats(r)
        hit += z > c2_bns.Z_CRIT
        shr.append(c2_bns.jump_share(rv, bv, z))
    rn = c2_bns.day_stats(rng.normal(0, 1e-3, 5))
    x = rng.normal(0, 1e-3, 40)  # независимая реализация (циклы) на одном дне
    n = len(x)
    bv_l = (np.pi / 2) * n / (n - 1) * sum(abs(x[i]) * abs(x[i - 1]) for i in range(1, n))
    mu = 2 ** (2 / 3) * math.exp(math.lgamma(7 / 6) - math.lgamma(0.5))
    tp_l = n * mu ** -3 * n / (n - 2) * sum(abs(x[i]) ** (4 / 3) * abs(x[i - 1]) ** (4 / 3) * abs(x[i - 2]) ** (4 / 3) for i in range(2, n))
    rv_l, got = float((x ** 2).sum()), c2_bns.day_stats(x)
    z_l = ((rv_l - bv_l) / rv_l) / np.sqrt(c2_bns.THETA * max(1.0, tp_l / bv_l ** 2) / n)
    flat = c2_bns.day_stats(np.array([1e-3, -1e-3] * 30))  # |r| = const: BV = (π/2)·RV > RV → s = 0
    res = {"ложных ≤ 3α (0,003)": fp <= 3 * 0.001, "скачок 20σ найден ≥ 99 %": hit / 500 >= 0.99, "доля s скачкового дня в (0,3; 1]": 0.3 < min(shr) and max(shr) <= 1.0,
           "n < 10 → z = nan": rn[3] != rn[3], "RV, BV, TP, z = независимая реализация": bool(np.allclose(got, (rv_l, bv_l, tp_l, z_l), rtol=1e-10)),
           "|r| = const → s = 0": c2_bns.jump_share(*flat[:2], flat[3]) == 0.0 and flat[1] > flat[0]}
    print(res, f"ложных {fp:.5f}, найдено {hit}/500, s скачковых дней {min(shr):.3f}…{max(shr):.3f}")
    print("bns:", "ok" if all(res.values()) else "FAIL")
    return all(res.values())


def k6e() -> bool:
    """G8: K6e = ln(J+ε) по четырём панельным столбцам; J = 0 даёт ln ε (не −23,03); jump_annualized не входит; ε = 1e-6."""
    p = engine.panel("dev")
    X, ok = c2_feat.build(p, {"timing": "d0", "jump": "k6e"})
    B = X[:, 3:]
    J = p[["jump", "jump_lag1", "jump_lag5", "jump_lag22"]].to_numpy(dtype=float)
    r = {"ширина блока 4": B.shape[1] == 4, "= ln(J+1e-6)": bool(np.allclose(B, np.log(J + 1e-6))), "ε = 1e-6": S.EPS_J == 1e-6,
         "нули → ln ε": bool(np.allclose(B[J == 0], np.log(1e-6))) and bool((J == 0).any())}
    print(r, "строк с J = 0:", int((J == 0).sum()))
    print("k6e:", "ok" if all(r.values()) else "FAIL")
    return all(r.values())


def k1() -> bool:
    """G9: правило R-К1: у K1r пригодны все строки, кроме первых 4 (rv_w) / 21 (rv_m) строк бумаги; у K1m — все."""
    p = engine.panel("dev")
    _, okr = c2_feat.build(p, {"timing": "d0"})
    _, okm = c2_feat.build(p, {"timing": "d0", "minp": True})
    excl = p.assign(o=okr).groupby("ticker")["o"].apply(lambda s: int((~s).sum()))
    r = {"K1r исключает ровно 21 строку каждой бумаги": bool((excl == 21).all()), "K1m не исключает": bool(okm.all())}
    print(r)
    print("k1:", "ok" if all(r.values()) else "FAIL")
    return all(r.values())


def _alter(y_from: int) -> pd.DataFrame:
    """Копия dev-панели: цели всех горизонтов строк с t⁺ > 31.12.(y_from−1) подменены (RV и признаки не тронуты)."""
    p = engine.panel("dev").copy()
    for h in (1, 5, 22):
        m = (p[f"tp{h}"] > pd.Timestamp(y_from - 1, 12, 31)).to_numpy()
        p.loc[m, f"y{h}"] = p.loc[m, f"y{h}"] * 7.0 + 1e-3
    return p


def pit() -> bool:
    """G10 (PIT): подмена целей с t⁺ > 31.12.(Y−1) не меняет прогнозы шагов ≤ Y (K7a, K4-R2, B0); шаги > Y меняются (проверка чувствительности)."""
    ok = True
    p0, h, Y = engine.panel("dev"), 5, 2019
    for name, cfg in (("K7a", c2_spec_cfg("K7", "K7a")), ("K4-R2", c2_spec_cfg("K4", "K4-R2")), ("B0", S.B0)):
        c2_engine._BASE.clear()
        a = c2_engine.base_forecast(cfg, h)
        engine._PANELS["dev"] = _alter(Y)
        c2_engine._BASE.clear()
        b = c2_engine.base_forecast(cfg, h)
        engine._PANELS["dev"] = p0
        c2_engine._BASE.clear()
        early, late = a["step"] <= Y, a["step"] > Y
        same = np.array_equal(a.loc[early, "lnf"], b.loc[early, "lnf"])
        sens = not np.array_equal(a.loc[late, "lnf"], b.loc[late, "lnf"])
        ok &= bool(same and sens)
        print(f"pit {name}: шаги ≤ {Y} без изменений={same}, шаги > {Y} реагируют={sens}")
    print("pit:", "ok" if ok else "FAIL")
    return ok


def c2_spec_cfg(stage: str, var: str) -> dict:
    return S.cfg_of(stage, var)


def const() -> bool:
    """G11: C-K3a-PIT — F = exp(s²/2) по остаткам прогнозов шага 2016 (независимый пересчёт); подмена целей года ≥ 2017 F не меняет."""
    a = c2_engine.base_forecast(S.B0, 5)
    pool = a[(a["date"].dt.year == 2016) & (a["tp"] <= pd.Timestamp(2016, 12, 31))]
    e = np.log(pool["y"] + 1e-10) - pool["lnf"]
    f_ind = float(np.exp(0.5 * e.var(ddof=1)))
    f_fun = c2_engine.f_const_2016(a)
    b = a.copy()
    b.loc[b["date"].dt.year >= 2017, "y"] *= 5.0
    r = {"F = независимый пересчёт": f_ind == f_fun, "F не зависит от целей 2017+": c2_engine.f_const_2016(b) == f_fun, "F > 1": f_fun > 1.0,
         "пул 2016 непуст, t⁺ ≤ 31.12.2016": len(pool) > 1000 and pool["tp"].max() <= pd.Timestamp(2016, 12, 31)}
    print(r, f"F = {f_fun:.6f}, пул {len(pool)}")
    print("const:", "ok" if all(r.values()) else "FAIL")
    return all(r.values())


def ew() -> bool:
    """G13: взвешенная К5a: w ≡ 1 = t1.fit.fit('fe') побитно; известный ответ — вес ≈ 0 на режиме B даёт МНК режима A; веса меняют прогноз K4-EW; дефектные EW (Δ = 0) не используются."""
    rng = np.random.default_rng(20261128)
    n = 6000
    X, tk = rng.normal(size=(n, 2)), rng.choice(np.array(["A", "B", "C"]), n)
    reg = np.arange(n) < n // 2  # режим A: наклоны (1, 2); режим B: (−3, 0,5)
    y = np.where(reg, X @ np.array([1.0, 2.0]), X @ np.array([-3.0, 0.5])) + np.array([{"A": 0.0, "B": 1.0, "C": 2.0}[t] for t in tk]) + rng.normal(0, 0.1, n)
    m1, mo = c2_fit.fit_fe_weighted(X, y, tk, np.ones(n)), fit.fit(X, y, tk, "fe")
    same = all(np.array_equal(m1["t"][t][0], mo["t"][t][0]) and m1["t"][t][1] == mo["t"][t][1] for t in "ABC")
    mw = c2_fit.fit_fe_weighted(X, y, tk, np.where(reg, 1.0, 1e-9))
    ma = fit.fit(X[reg], y[reg], tk[reg], "fe")
    near = all(np.allclose(mw["t"][t][0], ma["t"][t][0], atol=1e-4) and abs(mw["t"][t][1] - ma["t"][t][1]) < 1e-4 for t in "ABC")
    b0, w2 = c2_engine.base_forecast(S.B0, 5), c2_engine.base_forecast(S.cfg_of("K4", "K4-EW2"), 5)
    r = {"w ≡ 1 = fit('fe') побитно": same, "вес ≈ 0 на режиме B → МНК режима A": near,
         "EW над К5a ≠ B0 (веса применены)": not np.array_equal(b0["lnf"], w2["lnf"]), "дефектные id не в перечне фазы А": all(S.sid(v) != v for v in S.DEFECTIVE)}
    print(r)
    print("ew:", "ok" if all(r.values()) else "FAIL")
    return all(r.values())


def unchanged() -> bool:
    """G14: все ряды фазы А, кроме дефектных EW, записанные первым кодом, воспроизводятся текущим кодом побайтно (parquet = пересчёт)."""
    ok, n = True, 0
    for k, c in S.phase_a_cfgs().items():
        if k in S.DEFECTIVE:
            continue
        for h in (1, 5, 22):
            old = pd.read_parquet(engine.OUT / f"{S.PFX}{S.sid(k)}_h{h}.parquet")
            ok &= bool(old.equals(c2_engine.forecast(c, h)))
            n += 1
    print(f"unchanged: рядов {n}", "ok" if ok else "FAIL")
    return ok


def reg() -> bool:
    """G8: реестр цикла 2: пара зарегистрирована не позже записи ряда; дублей нет; ≤ 32 id и ≤ 96 пар; card= в каждой строке reg; результат у каждой пары."""
    from datetime import datetime
    from models_v2.gl3v.common import reestr
    from models_v2.gl3v.t1c2 import c2_runner as R
    rows = [r for r in reestr.read() if r["team"] == "T1" and r["cycle"] == R.CYCLE]
    regs = [r for r in rows if r["kind"] == "reg"]
    keys = [(r["id"], r["h"]) for r in regs]
    ok = len(keys) == len(set(keys)) and len({k[0] for k in keys}) <= 32 and len(keys) <= 96
    ok &= all(f"card={R.CARD_SHA[:8]}" in r["note"] for r in regs)
    for f in sorted(engine.OUT.glob("T1-C2-*_h*.parquet")):
        i, h = f.stem.rsplit("_h", 1)
        r = [x for x in regs if x["id"] == i and x["h"] == h]
        ok &= bool(r) and datetime.fromisoformat(r[0]["time"]).timestamp() <= f.stat().st_mtime + 1
    res = {(r["id"], r["h"]) for r in rows if r["kind"] == "res"}
    ok &= res == set(keys)
    print(f"reg: пар {len(keys)}, id {len({k[0] for k in keys})}, результатов {len(res)}", "ok" if ok else "FAIL")
    return ok


def md5_c1() -> str:
    h = hashlib.sha256()
    for f in sorted(engine.OUT.glob("T1-C1-*")) + sorted(engine.OUT.glob("T1_full_*")):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def main(argv: list) -> int:
    fns = {"--g1": g1, "--scope": scope, "--qlike": qlike, "--bns": bns, "--k6e": k6e, "--pit": pit, "--const": const, "--k1": k1, "--reg": reg, "--ew": ew, "--unchanged": unchanged}
    todo = [f for k, f in fns.items() if k in argv]
    if "--md5" in argv:
        print("sha256 прежних рядов цикла 1:", md5_c1())
        return 0
    return 0 if todo and all([f() for f in todo]) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
