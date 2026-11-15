"""W1-A: помесячный проход W1-A1 / W1-A1a / W1-A1b под процедурой R, слои X1 и W5-G над C (карточка, разд. «Обучение», «Ряды»); образец — `z_walk` (форма CKZ, один признак).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Код `r_*`, `cm_*`, `z_*` не правится (импорт). Протокол = S-RCK (`r_walk`): переоценка в первый торговый день месяца D, пул P (t⁺ ≤ D), |P| ≥ 630,
Λ = {0; 1e-1; 1e-2; 1e-3}, блоки V₃, V₂, V₁ по 126, T_b — пары раньше V_b, допуск ≥ 2 из 3, ничья — больший λ; c, m — по T_b (финал — по P); G — обычная QLIKE уровня F при замороженных π, β.
Признак: y = L^kind_Y − L^G дня d пары, Y — год даты переоценки D (все пары пула и дни прогноза месяца — от θ^Y, № 146); ỹ = clip((y − μ_T)/σ_T, ±3).
Маска `ok` — общая для трёх рядов года Y: пара с нефинитным y любого вида исключается из пула, в день прогноза без признака — C := C_S-RCK.
API: `KINDS` (id → вид), `OUTS`, `OUT_DIR`, `PART`; `feats(df, x) -> {Y: {dyn, stat, perm, ok}}`; `fit_month(ctx, y, ok, P, days, c0, ref, zero=False)`; `choose(ctx, y, P, zero)`;
`walk(ctx, F, kind, ref, positions=None, work=None, zero=False, quiet=False)`; `assemble(ctx, parts)`; `run(id, write=True)` — только после регистрации (`w1_reg.require`).
Запуск: python3 -W ignore -m models_v2.s18.wa_walk --run W1-A1|W1-A1a|W1-A1b (после «зарегистрировано»)."""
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
from models_v2.s18 import wa_model as WM

torch.set_num_threads(1)
KINDS = {"W1-A1": "dyn", "W1-A1a": "stat", "W1-A1b": "perm"}
OUT_DIR = WD.ROOT / "data/regen/harj_struct/W1/A"
OUTS = {k: k + ".parquet" for k in KINDS}
PART = OUT_DIR / "_part"
RCK = RW.R_DIR / "rck.parquet"


def feats(df: pd.DataFrame, x: pd.DataFrame) -> dict:
    pos = pd.DatetimeIndex(df["date"]).get_indexer(pd.DatetimeIndex(x["d"]))
    if (pos < 0).any():
        raise SystemExit("wa_walk: день d пары вне склада состояний")
    out = {}
    for Y in WD.YEARS:
        f = {k: WD.y_of(df, k, Y)[pos] for k in WD.KINDS}
        f["ok"] = np.all([np.isfinite(f[k]) for k in WD.KINDS], axis=0)
        out[Y] = f
    return out


def _zt(y, T, zero: bool):
    return np.zeros(len(y)) if zero else WM.ztil(y, *WM.std_stats(y, T))


def choose(ctx, y, P, zero: bool = False) -> tuple:
    G = {lam: [] for lam in RW.LAMS}
    for T, Vb in RW.blocks(P):     # обучение на T_b; валидация — обычная QLIKE уровня F на V_b
        c, m = RL.clip_stats(ctx.x0, T)
        zt, VT, VV = _zt(y, T, zero), ctx.view(T), ctx.view(Vb)
        base = float(RL.ell(ctx.rv[Vb], ctx.lnf0[Vb]).mean())
        for lam in RW.LAMS:
            th = WM.fit_head(VT, zt[T], lam, c, m)
            lnf = RL.ln_f(torch.as_tensor(WM.predict_lnc(th, VV, zt[Vb])), VV).numpy()
            G[lam].append(float(RL.ell(ctx.rv[Vb], lnf).mean()) - base)
    lam, w = RW.decide(G, "blocks")
    return lam, w, G


def fit_month(ctx, y, ok, P, days, c0, ref, zero: bool = False) -> dict:
    nan, n0 = float("nan"), len(P)
    if not zero:
        P = P[ok[P]]
    out = dict(active=False, lam=nan, w=(nan,) * 3, G=np.full((3, RW.NB), nan), c=nan, m=nan, n_train=len(P), theta=np.zeros(6), th_a=0.0, n_excl=n0 - len(P),
               n_clip=nan, y_ok=np.ones(len(days), bool), C=np.asarray(c0, float).copy())
    if len(P) < RW.MIN_POOL:
        return out
    lam, w, G = choose(ctx, y, P, zero)
    c, m = RL.clip_stats(ctx.x0, P)
    out.update(active=True, lam=lam, w=tuple(w[k] for k in RW.LAMS), c=c, m=m)
    for i, k in enumerate(RW.LAMS):
        out["G"][i, RW.NB - len(G[k]):] = G[k]
    if lam > 0.0:
        zt = _zt(y, P, zero)
        th = WM.fit_head(ctx.view(P), zt[P], lam, c, m)
        okd = np.ones(len(days), bool) if zero else ok[days]
        lnc = WM.predict_lnc(th, ctx.view(days), np.where(okd, zt[days], 0.0))
        clip = float("nan") if zero else float((np.abs(WM.ztil_raw(y[P], *WM.std_stats(y, P))) > WM.ZM.CLIP).mean())
        out.update(theta=th[:6].copy(), th_a=float(th[6]), n_clip=clip, y_ok=okd, C=np.where(okd, np.exp(lnc), np.asarray(ref, float)))
    return out


def code_key() -> str:
    h = hashlib.sha256()
    for n in ("r_loss", "r_walk", "wa_filt", "wa_data", "wa_model", "wa_walk"):
        h.update((Path(__file__).parent / (n + ".py")).read_bytes())
    return h.hexdigest()[:12]


def walk(ctx, F: dict, kind: str, ref, positions=None, work=None, zero: bool = False, quiet: bool = False) -> list:
    out, c8 = [], ctx.x["C"].to_numpy(float)
    for a, b in RW.month_bounds(ctx):
        if positions is not None and a not in positions:
            continue
        f = None if work is None else Path(work) / ("m%03d.pkl" % a)
        if f is not None and f.exists():
            out.append((a, b, pickle.loads(f.read_bytes())))
            continue
        t0, Y = time.time(), pd.Timestamp(ctx.x["d"].iloc[a]).year
        res = fit_month(ctx, F[Y][kind], F[Y]["ok"], RL.pool_of("CK", ctx.D, ctx.x, a), ctx.dp[a:b], c8[a:b], np.asarray(ref, float)[a:b], zero)
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(pickle.dumps(res))
        if not quiet:
            print("%s %s: пар %d, %.0f с" % (kind, pd.Timestamp(ctx.x["d"].iloc[a]).date(), res["n_train"], time.time() - t0), flush=True)
        out.append((a, b, res))
    return out


def assemble(ctx, parts: list) -> pd.DataFrame:
    df, n = RW.assemble("rck", ctx, parts), len(ctx.x)
    ex = dict(th_a=np.zeros(n), n_clip=np.full(n, np.nan), n_excl=np.zeros(n, int), y_ok=np.ones(n, int))
    for a, b, r in parts:
        ex["th_a"][a:b], ex["n_clip"][a:b], ex["n_excl"][a:b], ex["y_ok"][a:b] = r["th_a"], r["n_clip"], r["n_excl"], np.asarray(r["y_ok"], int)
    return pd.concat([df, pd.DataFrame(ex)], axis=1)


def run(rid: str, write: bool = True) -> pd.DataFrame:
    from models_v2.s18 import w1_reg
    w1_reg.require("A", rid)
    st, md = WD.load(WD.OUT)
    ctx = RC.make_ctx("CK")
    ref = pd.read_parquet(RCK)["C"].to_numpy(float)
    df = assemble(ctx, walk(ctx, feats(st, ctx.x), KINDS[rid], ref, work=PART / ("%s_%s" % (rid, code_key()))))
    p = OUT_DIR / OUTS[rid]
    if write:
        if p.exists():
            raise SystemExit("%s существует — перезапись отказана" % p)
        tmp = OUT_DIR / (OUTS[rid] + ".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(p)
    return df


if __name__ == "__main__":
    if "--run" in sys.argv:
        v, t0 = sys.argv[sys.argv.index("--run") + 1], time.time()
        if v not in KINDS:
            raise SystemExit("--run: id ∈ %s" % sorted(KINDS))
        print("%s: записано %d строк, %.0f с" % (v, len(run(v)), time.time() - t0))
    else:
        raise SystemExit("укажите --run W1-A1|W1-A1a|W1-A1b; проверки — models_v2.s18.wa_chk --all")
