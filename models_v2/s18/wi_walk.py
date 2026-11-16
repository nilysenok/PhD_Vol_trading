"""W2-I: помесячный проход вариантов факторного пилота под процедурой R, слои X1 и W5-G над C (карточка, разд. «Гибрид», «Признаки и варианты»); образец — `wa_walk` (не правится).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Протокол = W1-A1 / S-RCK: переоценка в первый торговый день месяца D, пул P (t⁺ ≤ D) ∩ маска, |P| ≥ 630, Λ = {0; 1e-1; 1e-2; 1e-3},
блоки V₃, V₂, V₁ по 126, T_b — пары раньше V_b, допуск ≥ 2 из 3, ничья — больший λ (`r_walk.decide`); c, m и μ, σ признаков — по T_b (финал — по P); G — обычная QLIKE уровня F при замороженных π, β.
Признаки месяца — от θ^{год D} склада W1-A (№ 146). День прогноза без признака — C := C_S-RCK (ожидается 0 таких дней).
Варианты: `IDS` id → ключ `wi_feat.CELLS`; абляции «при фиксированных» `FIXED` id → (источник, обнуляемые столбцы) — из кэша месяцев W2-I1, без подгонок.
API: `IDS`, `FIXED`, `OUT_DIR`, `PART`; `choose(ctx, F, Y, cols, P)`; `fit_month(ctx, F, Y, cols, P, days, c0, ref, fixed=None)`; `walk(ctx, F, rid, ref, positions=None, work=None, quiet=False)`;
`assemble(ctx, parts, cols)`; `code_key()`; `run(id, write=True)` — только после регистрации (`w1_reg.require`).
Набор «до слоёв» `SETS` id → ряд-источник: F := F_fr источника (00 — `F_fr` сохранённого `R/rck.parquet`, не пересчёт), без подгонок (`set_frame`).
Запуск: python3 -W ignore -m models_v2.s18.wi_walk --run W2-I1d|W2-I1s|W2-I1a|W2-I1|W2-I1c|W2-I1xI|W2-I1xA|W2-I1xS|W2-I1p11|W2-I1p10|W2-I1p01|W2-I1p00 (после «зарегистрировано»; x*, p* — после источников)."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import hashlib
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import r_walk_ctx as RC
from models_v2.s18 import wa_data as WD
from models_v2.s18 import wi_feat as WF
from models_v2.s18 import wi_model as WM

torch.set_num_threads(1)
IDS = {"W2-I1d": "d", "W2-I1s": "s", "W2-I1a": "a", "W2-I1": "i", "W2-I1c": "c"}
FIXED = {"W2-I1xI": (2,), "W2-I1xA": (0, 2), "W2-I1xS": (1, 2)}     # столбцы ("y", "s", "ys") W2-I1, обнуляемые при фиксированных
SETS = {"W2-I1p11": "W2-I1", "W2-I1p10": "W2-I1d", "W2-I1p01": "W2-I1s", "W2-I1p00": None}     # набор «до слоёв»: ряд-источник (None — S-RCK)
OUT_DIR = WD.ROOT / "data/regen/harj_struct/W2/I"
PART = OUT_DIR / "_part"
RCK = RW.R_DIR / "rck.parquet"


def choose(ctx, F, Y, cols, P) -> tuple:
    G = {lam: [] for lam in RW.LAMS}
    for T, Vb in RW.blocks(P):     # обучение на T_b; валидация — обычная QLIKE уровня F на V_b
        c, m = RL.clip_stats(ctx.x0, T)
        Z, VT, VV = WF.zmat(F, Y, T, cols), ctx.view(T), ctx.view(Vb)
        base = float(RL.ell(ctx.rv[Vb], ctx.lnf0[Vb]).mean())
        for lam in RW.LAMS:
            th = WM.fit_head(VT, Z[T], lam, c, m)["theta"]
            lnf = RL.ln_f(torch.as_tensor(WM.predict_lnc(th, VV, Z[Vb])), VV).numpy()
            G[lam].append(float(RL.ell(ctx.rv[Vb], lnf).mean()) - base)
    lam, w = RW.decide(G, "blocks")
    return lam, w, G


def fit_month(ctx, F, Y, cols, P, days, c0, ref, fixed: bool = False) -> dict:
    nan, n0, k = float("nan"), len(P), len(cols)
    ok = F[Y]["ok"]
    P = P[ok[P]]
    out = dict(active=False, lam=nan, w=(nan,) * 3, G=np.full((3, RW.NB), nan), c=nan, m=nan, n_train=len(P), theta=np.zeros(6), th_new=np.zeros(k), n_excl=n0 - len(P),
               n_clip={}, y_ok=np.ones(len(days), bool), C=np.asarray(c0, float).copy(), best=-1, funs=np.full(len(RL.SEEDS), nan), maxdev=nan)
    if fixed:
        out["C_fixed"] = {r: out["C"].copy() for r in FIXED}
    if len(P) < RW.MIN_POOL:
        return out
    lam, w, G = choose(ctx, F, Y, cols, P)
    c, m = RL.clip_stats(ctx.x0, P)
    out.update(active=True, lam=lam, w=tuple(w[q] for q in RW.LAMS), c=c, m=m)
    for i, q in enumerate(RW.LAMS):
        out["G"][i, RW.NB - len(G[q]):] = G[q]
    if lam > 0.0:
        Z = WF.zmat(F, Y, P, cols)
        fit = WM.fit_head(ctx.view(P), Z[P], lam, c, m)
        th, okd, Vd = fit["theta"], ok[days], ctx.view(days)
        Zd = np.where(okd[:, None], Z[days], 0.0)
        put = lambda t: np.where(okd, np.exp(WM.predict_lnc(t, Vd, Zd)), np.asarray(ref, float))
        lnc_r = np.array([WM.predict_lnc(x, Vd, Zd) for x in fit["xs"]])
        out.update(theta=th[:6].copy(), th_new=th[6:].copy(), n_clip=WF.n_clip(F, Y, P, cols), y_ok=okd, C=put(th), best=fit["best"], funs=fit["funs"],
                   maxdev=float(np.max(np.abs(lnc_r - lnc_r[fit["best"]]))))
        if fixed:
            out["C_fixed"] = {r: put(WM.zero_cols(th, idx)) for r, idx in FIXED.items()}
    return out


def code_key() -> str:
    h = hashlib.sha256()
    for n in ("r_loss", "r_walk", "wa_filt", "wa_data", "wa_model", "wi_feat", "wi_model", "wi_walk"):
        h.update((Path(__file__).parent / (n + ".py")).read_bytes())
    return h.hexdigest()[:12]


def walk(ctx, F: dict, rid: str, ref, positions=None, work=None, quiet: bool = False) -> list:
    cols, out, c8 = WF.CELLS[IDS[rid]], [], ctx.x["C"].to_numpy(float)
    for a, b in RW.month_bounds(ctx):
        if positions is not None and a not in positions:
            continue
        f = None if work is None else Path(work) / ("m%03d.pkl" % a)
        if f is not None and f.exists():
            out.append((a, b, pickle.loads(f.read_bytes())))
            continue
        t0, Y = time.time(), pd.Timestamp(ctx.x["d"].iloc[a]).year
        res = fit_month(ctx, F, Y, cols, RL.pool_of("CK", ctx.D, ctx.x, a), ctx.dp[a:b], c8[a:b], np.asarray(ref, float)[a:b], fixed=rid == "W2-I1")
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(pickle.dumps(res))
        if not quiet:
            print("%s %s: пар %d, λ* %s, %.0f с" % (rid, pd.Timestamp(ctx.x["d"].iloc[a]).date(), res["n_train"], res["lam"], time.time() - t0), flush=True)
        out.append((a, b, res))
    return out


def fixed_parts(parts: list, rid: str) -> list:
    return [(a, b, dict(r, C=r["C_fixed"][rid])) for a, b, r in parts]


def assemble(ctx, parts: list, cols) -> pd.DataFrame:
    df, n = RW.assemble("rck", ctx, parts), len(ctx.x)
    ex = {"th_" + c: np.zeros(n) for c in cols}
    ex.update(n_excl=np.zeros(n, int), y_ok=np.ones(n, int), best_start=np.full(n, -1), maxdev=np.full(n, np.nan), clip_y=np.full(n, np.nan), clip_s=np.full(n, np.nan))
    for a, b, r in parts:
        for j, c in enumerate(cols):
            ex["th_" + c][a:b] = r["th_new"][j]
        ex["n_excl"][a:b], ex["y_ok"][a:b], ex["best_start"][a:b], ex["maxdev"][a:b] = r["n_excl"], np.asarray(r["y_ok"], int), r["best"], r["maxdev"]
        ex["clip_y"][a:b], ex["clip_s"][a:b] = r["n_clip"].get("y", np.nan), r["n_clip"].get("s", np.nan)
    return pd.concat([df, pd.DataFrame(ex)], axis=1)


def inputs() -> tuple:
    st, _ = WD.load(WD.OUT)
    ctx = RC.make_ctx("CK")
    return ctx, WF.pair_feats(st, pd.read_parquet(WF.FEAT), ctx.x), pd.read_parquet(RCK)["C"].to_numpy(float)


def set_frame(rid: str) -> pd.DataFrame:
    """Набор «до слоёв X1/W5»: F := F_fr ряда-источника (00 — `F_fr` сохранённого S-RCK), d, t_plus, rv побитно = rck."""
    src = pd.read_parquet(RCK if SETS[rid] is None else OUT_DIR / (SETS[rid] + ".parquet"))
    rck = pd.read_parquet(RCK, columns=["d", "t_plus", "rv"])
    for k in ("d", "t_plus", "rv"):
        if not np.array_equal(src[k].to_numpy(), rck[k].to_numpy()):
            raise SystemExit("%s: %s источника ≠ rck" % (rid, k))
    f = src["F_fr"].to_numpy(float)
    if not (np.isfinite(f).all() and (f > 0).all()):
        raise SystemExit("%s: F_fr не конечен или ≤ 0" % rid)
    return pd.DataFrame(dict(d=rck["d"], t_plus=rck["t_plus"], rv=rck["rv"], F=f))


def run(rid: str, write: bool = True) -> pd.DataFrame:
    from models_v2.s18 import w1_reg
    w1_reg.require("I", rid)
    if rid in SETS:
        if SETS[rid] is not None and not (OUT_DIR / (SETS[rid] + ".parquet")).exists():
            raise SystemExit("%s: сначала --run %s" % (rid, SETS[rid]))
        return _write(set_frame(rid), rid, write)
    ctx, F, ref = inputs()
    src = "W2-I1" if rid in FIXED else rid
    work = PART / ("%s_%s" % (src, code_key()))
    if rid in FIXED:
        n_m = len(RW.month_bounds(ctx))
        if not work.exists() or len(list(work.glob("m*.pkl"))) != n_m:
            raise SystemExit("%s: нет полного кэша месяцев W2-I1 (%s) — сначала --run W2-I1" % (rid, work))
        df = assemble(ctx, fixed_parts(walk(ctx, F, src, ref, work=work, quiet=True), rid), WF.CELLS["i"])
    else:
        df = assemble(ctx, walk(ctx, F, rid, ref, work=work), WF.CELLS[IDS[rid]])
    return _write(df, rid, write)


def _write(df: pd.DataFrame, rid: str, write: bool) -> pd.DataFrame:
    p = OUT_DIR / (rid + ".parquet")
    if write:
        if p.exists():
            raise SystemExit("%s существует — перезапись отказана" % p)
        tmp = OUT_DIR / (rid + ".parquet.tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(p)
    return df


if __name__ == "__main__":
    if "--run" in sys.argv:
        v, t0 = sys.argv[sys.argv.index("--run") + 1], time.time()
        if v not in IDS and v not in FIXED and v not in SETS:
            raise SystemExit("--run: id ∈ %s" % sorted(set(IDS) | set(FIXED) | set(SETS)))
        print("%s: записано %d строк, %.0f с" % (v, len(run(v)), time.time() - t0))
    else:
        raise SystemExit("укажите --run <id>; проверки — models_v2.s18.wi_chk --pre | --post")
