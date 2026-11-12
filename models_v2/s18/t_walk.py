"""S-T-WALK (Ж-262; `S_T_SPEC.md`, разд. 4–5, 11.3): помесячный проход R для пяти рядов N1.6 — S-RCKT, S-RCKTp, S-RCKTs, S-RCKT0, S-RCDT — поверх замороженного S-RCK; слои X1 и W5-G над C_T.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Протокол R без изменений (импорт `r_walk.blocks/decide/month_bounds/MIN_POOL`, `r_loss.GRID/clip_stats/pool_of/level_arrays`): блоки V₃…V₁ по 126 закрытых пар, T_b раньше V_b, w ≥ 2 из 3, ничья — больший λ,
финал на всём P с c, m по P; включение |P| ≥ 630 (75 месяцев с 2020-08-03; раньше и при λ* = 0 C_T := `rck.C` копией). База выигрыша G и x⁰ — выпущенный `rck.F_fr`; база пары — θ_R дня d_j (заморожен).
Публичное API: `IDS`, `OUTS`, `T_DIR`, `FEAT_T`; `TCtx(x, rck, gap, lv, D)` (+ `with_rv`); `make_ctx(var, feat=None)`; `choose(ctx, form, P) -> (λ*, w, G)`; `fit_month(ctx, form, P, days, c0) -> dict`;
`walk_variant(var, ctx, positions=None, work=None)`; `assemble(var, ctx, parts) -> DataFrame` (колонки `rck.parquet` + delta0/delta1 (theta0/theta1 у S-RCDT), sL, zL); `run(var, write=True, out=T_DIR)` — отказ без ключа `S.T.registered` (c0 истинно) и id в реестре.
Запуск: `python3 -W ignore -m models_v2.s18.t_walk --check-nest | --check-pit | --check-frozen | --check-grad | --check | --synth | --run VAR` (проверки только читают; код — `t_walk_chk.py`)."""
from __future__ import annotations

import torch  # noqa: I001  (класс № 152: torch первым, потоки = 1)
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w3_core as C
from models_v2.s18 import cm_feat as CF
from models_v2.s18 import cm_layers as CL
from models_v2.s18 import cm_model as CM
from models_v2.s18 import cm_walk as CW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_reg as RG
from models_v2.s18 import r_walk as RW
from models_v2.s18 import t_model as TM

torch.set_num_threads(1)
LAMS, MIN_POOL = RL.GRID, RW.MIN_POOL
IDS = {"rckt": "S-RCKT", "rcktp": "S-RCKTp", "rckts": "S-RCKTs", "rckt0": "S-RCKT0", "rcdt": "S-RCDT"}
OUTS = {v: v + ".parquet" for v in IDS}
T_DIR = C.ROOT / "data/regen/harj_struct/T"
FEAT_T, RCK = T_DIR / "feat_t.parquet", C.ROOT / "data/regen/harj_struct/R/rck.parquet"
_CACHE: dict = {}


class TCtx:
    arch = "CK"

    def __init__(self, x, rck, gap, lv, D):
        self.x, self.rck, self.gap, self.lv, self.D = x, rck, gap, lv, D
        self.rv, self.lnf0 = D.rv, np.log(rck["F_fr"].to_numpy(float))
        self.x0 = self.rv / np.exp(self.lnf0)
        self.dp = np.arange(len(x))

    def view(self, sel):
        return RL.view(self.D, self.lv, sel)

    def with_rv(self, rv, lnf0=None) -> "TCtx":
        kw = {k: getattr(self.D, k) for k in TM.FIELDS}
        c = TCtx(self.x, self.rck, self.gap, self.lv, TM.TData(**{**kw, "rv": rv}))
        if lnf0 is not None:
            c.lnf0, c.x0 = lnf0, c.rv / np.exp(lnf0)
        return c


def base_inputs() -> tuple:
    if "b" not in _CACHE:
        x, gap, Dc = CW.inputs("CK", CF.load_feat())
        rck = pd.read_parquet(RCK)
        if not (pd.DatetimeIndex(rck["d"]) == pd.DatetimeIndex(x["d"])).all():
            raise SystemExit("rck.parquet и окно M: даты расходятся")
        _CACHE["b"] = (x, gap, Dc, rck, RL.level_arrays("CK", x=x), TM.frozen_parts(x, rck, Dc))
    return _CACHE["b"]


def make_ctx(var: str, feat=None) -> TCtx:
    x, gap, _, rck, lv, (mr, ep) = base_inputs()
    sl, zl = TM.features(var, pd.read_parquet(FEAT_T) if feat is None else feat, x["d"])
    return TCtx(x, rck, gap, lv, TM.TData(rv=x["rv"], c8=x["C"], mr=mr, ep=ep, cr=rck["C"], sl=sl, zl=zl))


def choose(ctx: TCtx, form: str, P) -> tuple:
    G = {lam: [] for lam in LAMS}
    for T, Vb in RW.blocks(P):
        c, m, VT, VV = *RL.clip_stats(ctx.x0, T), ctx.view(T), ctx.view(Vb)
        base = float(RL.ell(ctx.rv[Vb], ctx.lnf0[Vb]).mean())
        for lam in LAMS:
            lnf = RL.ln_f(torch.as_tensor(TM.predict_lnc(TM.fit(VT, form, lam, c, m), VV, form)), VV).numpy()
            G[lam].append(float(RL.ell(ctx.rv[Vb], lnf).mean()) - base)
    lam, w = RW.decide(G, "blocks")
    return lam, w, G


def fit_month(ctx: TCtx, form: str, P, days, c0) -> dict:
    nan = float("nan")
    out = dict(active=False, lam=nan, w=(nan,) * 3, G=np.full((3, RW.NB), nan), c=nan, m=nan, n_train=len(P), theta=np.zeros(TM.NP[form]), C=np.asarray(c0, float).copy())
    if len(P) < MIN_POOL:
        return out
    lam, w, G = choose(ctx, form, P)
    out.update(active=True, lam=lam, w=tuple(w[k] for k in LAMS), c=RL.clip_stats(ctx.x0, P)[0], m=RL.clip_stats(ctx.x0, P)[1])
    for i, k in enumerate(LAMS):
        out["G"][i, RW.NB - len(G[k]):] = G[k]
    if lam > 0.0:
        th = TM.fit(ctx.view(P), form, lam, out["c"], out["m"])
        out.update(theta=np.mean(th, axis=0), C=np.exp(TM.predict_lnc(th, ctx.view(days), form)))
    return out


def code_key() -> str:
    h = hashlib.sha256()
    for n in ("r_loss", "r_walk", "t_model", "t_walk"):
        h.update((Path(__file__).parent / (n + ".py")).read_bytes())
    return h.hexdigest()[:12]


def walk_variant(var: str, ctx: TCtx, positions=None, work=None) -> list:
    form, out, c0 = TM.SRC[var][0], [], ctx.rck["C"].to_numpy(float)
    for a, b in RW.month_bounds(ctx):
        if positions is not None and a not in positions:
            continue
        f = None if work is None else Path(work) / ("m%03d.pkl" % a)
        if f is not None and f.exists():
            out.append((a, b, pickle.loads(f.read_bytes())))
            continue
        t0 = time.time()
        res = fit_month(ctx, form, RL.pool_of("CK", ctx.D, ctx.x, a), ctx.dp[a:b], c0[a:b])
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(pickle.dumps(res))
        print("%s %s: пар %d, λ* %s, %.0f с" % (var, pd.Timestamp(ctx.x["d"].iloc[a]).date(), res["n_train"], res["lam"], time.time() - t0), flush=True)
        out.append((a, b, res))
    return out


def assemble(var: str, ctx: TCtx, parts: list) -> pd.DataFrame:
    x, rck, form, n = ctx.x, ctx.rck, TM.SRC[var][0], len(ctx.x)
    col = {k: np.full(n, np.nan) for k in ("lam", "c", "m")}
    w, G, Cc, ntr, act = np.full((n, 3), np.nan), np.full((n, 9), np.nan), rck["C"].to_numpy(float).copy(), np.zeros(n, int), np.zeros(n, bool)
    th, rr = np.zeros((n, TM.NP[form])), np.full(n, np.datetime64("NaT"), "datetime64[ns]")
    for a, b, r in parts:
        Cc[a:b], ntr[a:b], act[a:b], th[a:b], rr[a:b] = r["C"], r["n_train"], r["active"], r["theta"], np.datetime64(x["d"].iloc[a])
        w[a:b], G[a:b] = np.asarray(r["w"], float), r["G"].ravel()
        for k in col:
            col[k][a:b] = r[k]
    lay, lvx = CL.layers(x, Cc, ctx.gap), RL.level_arrays("CK", x=x)
    df = pd.DataFrame(dict(d=x["d"].to_numpy(), t_plus=x["t_plus"].to_numpy(), rv=x["rv"].to_numpy(float), cfg8=x["C"].to_numpy(float), C=Cc,
                           F_fr=np.exp((1.0 - lvx.pi) * lvx.lnb + lvx.pi * np.log(Cc) + lvx.bg), X1_R=lay["X1_V"], F=lay["F"], pi=lay["pi"], beta_gap=lay["beta_gap"],
                           refit_date=lay["refit_date"], refit_R=rr, active=act, lam=col["lam"]))
    for i, k in enumerate(RW.LK):
        df["w_" + k] = w[:, i]
    for i, k in enumerate(RW.LK):
        for b in range(RW.NB):
            df["G_%s_b%d" % (k, b + 1)] = G[:, i * RW.NB + b]
    for k in ("c", "m"):
        df[k] = col[k]
    df["n_train"] = ntr
    nm = ("theta0", "theta1") if form == "DT" else ("delta0", "delta1")
    ex = pd.DataFrame({nm[0]: th[:, 0], nm[1]: th[:, 1] if th.shape[1] > 1 else 0.0, "sL": ctx.D.sl, "zL": ctx.D.zl})
    return pd.concat([df, rck[list(CM.NAMES["CK"])].reset_index(drop=True), ex], axis=1)


def guard(var: str) -> None:
    RG.require(IDS[var])
    cp = json.loads(RG.CKPT.read_text())
    if not isinstance(cp.get("S.T.registered"), dict) or cp["S.T.registered"].get("c0") is not True:
        raise SystemExit("нет ключа S.T.registered с c0 истинным — счёт отказан (реестр до прогноза)")


def run(var: str, write: bool = True, out: Path = T_DIR) -> pd.DataFrame:
    guard(var)
    ctx = make_ctx(var)
    df = assemble(var, ctx, walk_variant(var, ctx, work=out / "_part" / ("%s_%s" % (var, code_key()))))
    p = out / OUTS[var]
    if write:
        if p.exists() and not RW._same(pd.read_parquet(p), df):
            raise SystemExit("%s: существует и отличается от пересчёта — перезапись отказана" % p)
        tmp = out / (OUTS[var] + ".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(p)
    return df


if __name__ == "__main__":
    if "--run" in sys.argv:
        v, t0 = sys.argv[sys.argv.index("--run") + 1], time.time()
        print("%s: записано %d строк, %.0f с" % (v, len(run(v)), time.time() - t0))
    else:
        from models_v2.s18 import t_walk_chk as K
        names = {"--check": K.check, "--check-pit": K.check_pit, "--check-nest": K.check_nest, "--check-frozen": K.check_frozen, "--check-grad": K.check_grad, "--synth": K.synth}
        k = [a for a in sys.argv if a in names]
        if not k:
            raise SystemExit("укажите --run VAR или одну из проверок: " + ", ".join(names))
        b = K.check_pit(syn=True) if k[0] == "--check-pit" and "--syn" in sys.argv else names[k[0]]()   # --syn: код W.G2 на синтетической RV (до регистрации)
        print("%s: %s" % (k[0], "ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
