"""W1-E-WALK (Ж-274, команда E; `docs/otchety/harj_struct/W1/E/CARD.md`, разд. 5–6): помесячный проход R для W1-E1, W1-E1a, W1-E1b поверх замороженного S-RCK; слои X1 и W5-G над C_E.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Протокол R без изменений, по образцу `t_walk` (импорт `r_walk.blocks/decide/month_bounds/MIN_POOL/NB/LK/_same`, `r_loss.GRID/clip_stats/pool_of/level_arrays/ell/ln_f`):
блоки V₃…V₁ по 126 закрытых пар, T_b раньше V_b, w ≥ 2 из 3, ничья — больший λ; финал на всём P с c, m по P; включение |P| ≥ 630 (с 2020-08-03; раньше и при λ* = 0 C_E := `rck.C` копией).
База выигрыша G и x⁰ — выпущенный `rck.F_fr`; база пары — θ_R дня d_j (заморожен).
Признак s̃ — склад `we_data` (версия `we-data-1`); маска дней M = s̃ и s̃ контроля конечны (одинаковое включение трёх рядов, № 174); вне M s̃ := 0 (компонент выключен).
Публичное API: `IDS`, `OUT`, `PART`; `WCtx`; `make_ctx(var, store=None)`; `choose`, `fit_month`, `walk_variant`, `assemble`; `run(var, write=True, out=OUT)` — отказ без строки id в реестре и без ключа регистрации команды E.
Запуск: `python3 -W ignore -m models_v2.s18.we_walk --run VAR` (VAR ∈ we1, we1a, we1b; через `w1_queue`)."""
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
from models_v2.s18 import r_walk as RW
from models_v2.s18 import w1_reg as WR
from models_v2.s18 import we_data as WD
from models_v2.s18 import we_model as WM

torch.set_num_threads(1)
LAMS, MIN_POOL = RL.GRID, RW.MIN_POOL
IDS = {"we1": "W1-E1", "we1a": "W1-E1a", "we1b": "W1-E1b"}
OUT = C.ROOT / "data/regen/harj_struct/W1/E"
PART = WD.SCR.parent / "_part"
RCK = C.ROOT / "data/regen/harj_struct/R/rck.parquet"
_CACHE: dict = {}


class WCtx:
    arch = "CK"

    def __init__(self, x, rck, gap, lv, D):
        self.x, self.rck, self.gap, self.lv, self.D = x, rck, gap, lv, D
        self.rv, self.lnf0 = D.rv, np.log(rck["F_fr"].to_numpy(float))
        self.x0 = self.rv / np.exp(self.lnf0)
        self.dp = np.arange(len(x))

    def view(self, sel):
        return RL.view(self.D, self.lv, sel)

    def with_rv(self, rv, lnf0=None) -> "WCtx":
        kw = {k: getattr(self.D, k) for k in WM.FIELDS}
        c = WCtx(self.x, self.rck, self.gap, self.lv, WM.WData(**{**kw, "rv": rv}))
        if lnf0 is not None:
            c.lnf0, c.x0 = lnf0, c.rv / np.exp(lnf0)
        return c

    def with_sl(self, sl) -> "WCtx":
        kw = {k: getattr(self.D, k) for k in WM.FIELDS}
        return WCtx(self.x, self.rck, self.gap, self.lv, WM.WData(**{**kw, "sl": sl}))


def base_inputs() -> tuple:
    if "b" not in _CACHE:
        x, gap, Dc = CW.inputs("CK", CF.load_feat())
        rck = pd.read_parquet(RCK)
        if not (pd.DatetimeIndex(rck["d"]) == pd.DatetimeIndex(x["d"])).all():
            raise SystemExit("rck.parquet и окно M: даты расходятся")
        _CACHE["b"] = (x, gap, Dc, rck, RL.level_arrays("CK", x=x), WM.frozen_parts(x, rck, Dc))
    return _CACHE["b"]


def features(var: str, store: pd.DataFrame, d) -> tuple:
    """-> (sl на датах d, маска M). M = s и s_rot конечны; вне M sl = 0."""
    if not pd.DatetimeIndex(d).isin(store.index).all():
        raise SystemExit("дата пары не на сетке склада W1-E")
    g = store.reindex(pd.DatetimeIndex(d))
    s, sr = g["s"].to_numpy(float), g["s_rot"].to_numpy(float)
    M = np.isfinite(s) & np.isfinite(sr)
    src = {"we1": s, "we1a": np.ones(len(s)), "we1b": sr}[var]
    return np.where(M, src, 0.0), M


def make_ctx(var: str, store: pd.DataFrame | None = None) -> WCtx:
    x, gap, Dc, rck, lv, (mr, ec) = base_inputs()
    sl, _ = features(var, WD.load() if store is None else store, x["d"])
    D = WM.WData(rv=x["rv"], c8=x["C"], mr=mr, ec=ec, sc=Dc.sc, zc=Dc.zc, sl=sl, cr=rck["C"])
    return WCtx(x, rck, gap, lv, D)


def choose(ctx: WCtx, P) -> tuple:
    G = {lam: [] for lam in LAMS}
    for T, Vb in RW.blocks(P):
        c, m, VT, VV = *RL.clip_stats(ctx.x0, T), ctx.view(T), ctx.view(Vb)
        base = float(RL.ell(ctx.rv[Vb], ctx.lnf0[Vb]).mean())
        for lam in LAMS:
            lnf = RL.ln_f(torch.as_tensor(WM.predict_lnc(WM.fit(VT, lam, c, m), VV)), VV).numpy()
            G[lam].append(float(RL.ell(ctx.rv[Vb], lnf).mean()) - base)
    lam, w = RW.decide(G, "blocks")
    return lam, w, G


def fit_month(ctx: WCtx, P, days, c0) -> dict:
    nan = float("nan")
    out = dict(active=False, lam=nan, w=(nan,) * 3, G=np.full((3, RW.NB), nan), c=nan, m=nan, n_train=len(P), theta=np.zeros(WM.NP), C=np.asarray(c0, float).copy())
    if len(P) < MIN_POOL:
        return out
    lam, w, G = choose(ctx, P)
    c, m = RL.clip_stats(ctx.x0, P)
    out.update(active=True, lam=lam, w=tuple(w[k] for k in LAMS), c=c, m=m)
    for i, k in enumerate(LAMS):
        out["G"][i, RW.NB - len(G[k]):] = G[k]
    if lam > 0.0:
        th = WM.fit(ctx.view(P), lam, c, m)
        out.update(theta=np.mean(th, axis=0), C=np.exp(WM.predict_lnc(th, ctx.view(days))))
    return out


def code_key() -> str:
    h = hashlib.sha256()
    for n in ("r_loss", "r_walk", "we_data", "we_model", "we_walk"):
        h.update((Path(__file__).parent / (n + ".py")).read_bytes())
    h.update(json.dumps(sorted(_store_manifest().items()), ensure_ascii=False, default=str).encode())
    return h.hexdigest()[:12]


def _store_manifest() -> dict:
    d = WD.OUT_REG if (WD.OUT_REG / WD.STORE).exists() else WD.SCR
    return json.loads((d / WD.MANIFEST).read_text())


def walk_variant(var: str, ctx: WCtx, positions=None, work=None) -> list:
    out, c0 = [], ctx.rck["C"].to_numpy(float)
    for a, b in RW.month_bounds(ctx):
        if positions is not None and a not in positions:
            continue
        f = None if work is None else Path(work) / ("m%03d.pkl" % a)
        if f is not None and f.exists():
            out.append((a, b, pickle.loads(f.read_bytes())))
            continue
        t0 = time.time()
        res = fit_month(ctx, RL.pool_of("CK", ctx.D, ctx.x, a), ctx.dp[a:b], c0[a:b])
        if work is not None:
            Path(work).mkdir(parents=True, exist_ok=True)
            (Path(work) / ("m%03d.pkl" % a)).write_bytes(pickle.dumps(res))
        print("%s %s: пар %d, λ* %s, %.0f с" % (var, pd.Timestamp(ctx.x["d"].iloc[a]).date(), res["n_train"], res["lam"], time.time() - t0), flush=True)
        out.append((a, b, res))
    return out


def assemble(var: str, ctx: WCtx, parts: list) -> pd.DataFrame:
    x, rck, n = ctx.x, ctx.rck, len(ctx.x)
    col = {k: np.full(n, np.nan) for k in ("lam", "c", "m")}
    w, G, Cc, ntr, act = np.full((n, 3), np.nan), np.full((n, 9), np.nan), rck["C"].to_numpy(float).copy(), np.zeros(n, int), np.zeros(n, bool)
    th, rr = np.zeros((n, WM.NP)), np.full(n, np.datetime64("NaT"), "datetime64[ns]")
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
    ex = pd.DataFrame({"delta0": th[:, 0], "delta1": th[:, 1], "sl": ctx.D.sl, "zc": ctx.D.zc})
    return pd.concat([df, rck[list(CM.NAMES["CK"])].reset_index(drop=True), ex], axis=1)


def guard(var: str) -> None:
    WR.require("E", IDS[var])
    cp = json.loads(WR.CKPT.read_text())
    if not isinstance(cp.get("S.W1.E.registered"), dict) or IDS[var] not in cp["S.W1.E.registered"].get("ids", []):
        raise SystemExit("нет ключа регистрации команды E с %s — счёт отказан (реестр до прогона)" % IDS[var])


def run(var: str, write: bool = True, out: Path = OUT) -> pd.DataFrame:
    guard(var)
    ctx = make_ctx(var)
    df = assemble(var, ctx, walk_variant(var, ctx, work=PART / ("%s_%s" % (var, code_key()))))
    p = Path(out) / (IDS[var] + ".parquet")
    if write:
        if p.exists() and not RW._same(pd.read_parquet(p), df):
            raise SystemExit("%s: существует и отличается от пересчёта — перезапись отказана" % p)
        Path(out).mkdir(parents=True, exist_ok=True)
        df.to_parquet(Path(out) / (IDS[var] + ".parquet.tmp"), index=False)
        (Path(out) / (IDS[var] + ".parquet.tmp")).replace(p)
    return df


if __name__ == "__main__":
    if "--run" not in sys.argv:
        raise SystemExit("укажите --run VAR (%s); проверки — models_v2.s18.we_chk" % ", ".join(IDS))
    v, t0 = sys.argv[sys.argv.index("--run") + 1], time.time()
    if v not in IDS:
        raise SystemExit("VAR ∉ %s" % ", ".join(IDS))
    print("%s: записано %d строк, %.0f с" % (v, len(run(v)), time.time() - t0))
