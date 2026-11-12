"""S-B10-IMPL-3 (Ж-260; `S_B10_SPEC.md`, разд. 6.5, 10.4): нулевое распределение полной процедуры Б10 на синтетике (как `rd_eval_null`). Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, не OOS.
Мир: RV_syn = F⁰·Z, F⁰ = W5-G (`w5g.parquet`, не S-RCK), Z — `z_walk_syn.noise` (логнормальный σ 0,5, 1 % скачков ×30, E Z = 1), seeds шума 0…9. Признаки, B, cfg8, пулы, календарь — реальные.
В синтетическом мире пересчитывается ВСЁ состояние (π^base, η, α, β — слои над RV_syn: `x["rv"]` и `D.rv` подменены) и полные процедуры S-B10 и S-B10P. Ноль — те же слои над cfg8 при b = 0 и RV_syn.
Печатаются и пишутся (`S_B10_NULL.csv`, до ключа `S.B10.eval`): Δ_null = QLIKE(процедура) − QLIKE(ноль) на активных датах, % QLIKE(ноль); доля месяцев (θ, b) ≠ 0; ρ_PK и R_c (разд. 6.1–6.2, референс — ноль синтетики).
Публичное API: `SEEDS`, `OUT`, `synth_ctx(cx, seed)`, `zero_series(cs)`, `run_seed(cx, seed) -> [dict]`, `parts_stats`, `summary`, `abs_bounds`, `rule_abs`, `texts`, `read`, `run`, `check` (R.G3, только чтение; пересчёт строк seed 0 и ноля).
Запуск: `python3 -W ignore -m models_v2.s18.b10_null --run | --check`."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)

import contextlib
import copy
import io
import sys
import time

import numpy as np
import pandas as pd

from models_v2.s18 import b10_layers as BL
from models_v2.s18 import b10_reg as REG
from models_v2.s18 import b10_walk as BW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import z_walk_syn as SYN
from models_v2.s18.r_walk_ctx import Ctx

SEEDS, VARS = tuple(range(10)), ("b10", "b10p")
OUT = REG.ROOT / "docs/otchety/harj_struct/S_B10_NULL.csv"
ITEMS = ("qlike_rel_pct", "share_nonzero", "rho_pk", "r_c")
HEAD = ("# исследовательский результат на раскрытой истории, не OOS; гипотеза выбрана после просмотра S-R, S-L, S-Z, S-RCD\n"
        "# нулевое распределение полной процедуры Б10 (разд. 6.5): синтетика RV_syn = W5-G·Z (Z логнормальный σ 0,5 и 1 % скачков ×30, E Z = 1), seeds шума 0–9; состояние (π^base, η, α, β) пересчитано над RV_syn; "
        "qlike_rel_pct = 100·(QLIKE(процедура) − QLIKE(ноль))/QLIKE(ноль) на датах активных месяцев; ноль = слои над cfg8 при b = 0; share_nonzero — доля активных месяцев (θ, b) ≠ 0; "
        "rho_pk, r_c — разд. 6.1–6.2 против нуля синтетики; соразмерность: разность двух обученных процедур примерно в √2 шире, при 10 шумах квантили ≈ минимум и максимум\n")


def f0_of(cx) -> np.ndarray:
    return pd.read_parquet(RL.W5G, columns=["F"])["F"].to_numpy(float)


def synth_ctx(cx, seed: int) -> Ctx:
    rv = f0_of(cx) * SYN.noise(len(cx.x), seed)
    x2, D2 = cx.x.copy(), copy.copy(cx.D)
    x2["rv"], D2.rv = rv, rv
    return Ctx("CK", D2, cx.lv, x2, cx.gap, cx.dp)


def zero_series(cs) -> pd.DataFrame:
    """Ноль синтетики: слои над cfg8 при b = 0 и RV_syn (состояние пересчитано)."""
    return BL.layers(cs.x, cs.x["C"].to_numpy(float), cs.gap, np.zeros(2))


def parts_stats(cs, df: pd.DataFrame, z: pd.DataFrame, parts: list) -> dict:
    """Δ_null, доля месяцев (θ, b) ≠ 0, ρ_PK, R_c на активных датах df (референс — ноль z)."""
    act, rv = df["active"].to_numpy(bool), cs.x["rv"].to_numpy(float)
    q1, q0 = RL.ell(rv[act], np.log(df["F"].to_numpy(float)[act])).mean(), RL.ell(rv[act], np.log(z["F"].to_numpy(float)[act])).mean()
    lc, l8, lb = np.log(df["C"].to_numpy(float)), np.log(cs.x["C"].to_numpy(float)), np.log(cs.x["M"].to_numpy(float))
    P = (df["pi"].to_numpy(float) - z["pi"].to_numpy(float)) * (0.5 * (lc + l8) - lb)
    K = 0.5 * (df["pi"].to_numpy(float) + z["pi"].to_numpy(float)) * (lc - l8)
    P, K = P[act], K[act]
    den = np.sum(np.abs(P) + np.abs(K))
    nz = [bool(r["lam"] > 0) for _, _, r in parts if r["active"]]
    return dict(n_active=int(act.sum()), qlike_rel_pct=100.0 * (q1 / q0 - 1.0), share_nonzero=float(np.mean(nz)),
                rho_pk=float(np.corrcoef(P, K)[0, 1]) if P.std() > 0 and K.std() > 0 else float("nan"), r_c=float(1.0 - np.sum(np.abs(P + K)) / den) if den > 0 else float("nan"))


def run_seed(cx, seed: int) -> list:
    cs, rows = synth_ctx(cx, seed), []
    z = zero_series(cs)
    for var in VARS:
        with contextlib.redirect_stdout(io.StringIO()):
            parts = BW.walk(var, cx=cs)
            df = BW.assemble(var, parts, cs)
        rows.append(dict(kind="seed", seed=seed, var=var, **parts_stats(cs, df, z, parts)))
    return rows


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    s, out = rows[rows["kind"] == "seed"], []
    for var in VARS:
        for it in ITEMS:
            v = s.loc[s["var"] == var, it].to_numpy(float)
            v = v[~np.isnan(v)]
            out += [dict(kind="summary", var=var, item=it, stat=n, value=float(f(v)) if len(v) > 1 else float("nan")) for n, f in
                    (("mean", np.mean), ("std", lambda a: np.std(a, ddof=1)), ("q05", lambda a: np.percentile(a, 5)), ("q95", lambda a: np.percentile(a, 95)))]
    return pd.DataFrame(out)


def abs_bounds(seeds: pd.DataFrame, var: str = "b10") -> tuple:
    """5 и 95 % распределения |Δ_null| по seeds шума (при 10 шумах — почти min и max)."""
    a = np.abs(seeds.loc[seeds["var"] == var, "qlike_rel_pct"].to_numpy(float))
    return float(np.percentile(a, 5)), float(np.percentile(a, 95))


def rule_abs(delta: float, lo: float, hi: float) -> str:
    return "не отличим от шума процедуры" if lo <= abs(delta) <= hi else "вне 5–95 % распределения модуля Δ_null"


def texts(rows: pd.DataFrame) -> str:
    return HEAD + pd.concat([rows, summary(rows)], ignore_index=True).to_csv(index=False, lineterminator="\n", float_format="%.12g")


def read(p=OUT) -> tuple:
    d = pd.read_csv(p, comment="#")
    return d[d["kind"] == "seed"].reset_index(drop=True), d[d["kind"] == "summary"].reset_index(drop=True)


def run() -> None:
    for i in REG.IDS:
        REG.require(i)
    cx, rows = BW.ctx(), []
    for s in SEEDS:
        t0 = time.time()
        rows += run_seed(cx, s)
        print("шум seed %d: %s, %.0f с" % (s, "; ".join("%s Δ_null %+.4f %%, доля θ,b≠0 %.3f, ρ_PK %.3f, R_c %.3f" % (r["var"], r["qlike_rel_pct"], r["share_nonzero"], r["rho_pk"], r["r_c"]) for r in rows[-2:]), time.time() - t0), flush=True)
    OUT.write_text(texts(pd.DataFrame(rows)), encoding="utf-8")


def check() -> list:
    if not OUT.exists():
        return ["нет S_B10_NULL.csv"]
    h0, (s, m) = OUT.read_bytes(), read()
    bad = ["seeds ≠ 0…9 × (b10, b10p)"] * (sorted(zip(s["seed"], s["var"])) != sorted((i, v) for i in SEEDS for v in VARS))
    cx, f0 = BW.ctx(), f0_of(BW.ctx())
    rvs = [synth_ctx(cx, i).x["rv"].to_numpy(float) for i in SEEDS]
    bad += ["синтетика совпала с реальной RV"] * any(np.array_equal(r, cx.x["rv"].to_numpy(float)) for r in rvs)
    bad += ["10 шумов не различаются"] * (len({r.tobytes() for r in rvs}) != len(SEEDS))
    cs = synth_ctx(cx, 0)
    z, ref = zero_series(cs), BL.layers(cs.x, cs.x["C"].to_numpy(float), cs.gap, np.zeros(2))
    bad += ["ноль синтетики ≠ слои над cfg8 при RV_syn"] * (not np.array_equal(z["F"].to_numpy(float), ref["F"].to_numpy(float)))
    bad += ["ноль синтетики совпал с W5-G реальной RV (состояние не пересчитано)"] * np.array_equal(z["F"].to_numpy(float), f0)
    for r in run_seed(cx, 0):     # пересчёт строк seed 0 (весь проход)
        g = s[(s["seed"] == 0) & (s["var"] == r["var"])]
        bad += ["строка seed 0 %s ≠ пересчёту" % r["var"]] * (len(g) != 1 or not np.allclose(g[list(ITEMS)].to_numpy(float), [[r[k] for k in ITEMS]], rtol=1e-9, atol=1e-12, equal_nan=True))
    want = summary(s.assign(kind="seed")).set_index(["var", "item", "stat"])["value"]
    got = m.set_index(["var", "item", "stat"])["value"]
    bad += ["сводка ≠ пересчёту из строк seeds"] * (not (len(got) == len(want) and np.allclose(got.loc[want.index], want, rtol=1e-9, atol=1e-12, equal_nan=True)))
    return bad + ["--check изменил файл"] * (OUT.read_bytes() != h0)


if __name__ == "__main__":
    if "--run" in sys.argv:
        run()
    elif "--check" in sys.argv:
        b = check()
        print("b10_null --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --run или --check")
