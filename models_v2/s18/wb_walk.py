"""W1-B (Ж-274, команда B; `docs/otchety/harj_struct/W1/B/CARD.md` разд. 2, 6, 7): помесячный проход R с памятью аналогов — W1-B1 (sim), W1-B1a (perm), W1-B1b (rec); unif — вложение S-RCK.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Протокол S-RCK без изменений (`r_walk`: месяцы, пул t⁺ ≤ D по возрастанию t⁺, |P| ≥ 630, Λ, 3 блока × 126, `r_walk.decide`, 5 перезапусков); отличие — память каждого запроса:
G_{λ,b} = mean_{j∈V_b}[ℓ(RV_j, F_j(θ̂_{λ,T_b,j})) − ℓ(RV_j, F_j(0))], θ̂ — подгонка на T_b с весами запроса j; прогноз дня d — θ̂ на P с весами дня d при λ*. Слои X1, W5 — `r_walk.assemble` (без правок).
Публичное API:
- `IDS` (вид → id реестра), `OUT_DIR` = data/regen/harj_struct/W1/B, `WORK` — scratchpad w1/b/work; `base()` — входы один раз на процесс (x, gap, D, ctx, feat, Z).
- `ctx_with(D=None, Z=None)` — контекст S-RCK (`r_walk.Ctx`) над данными D; `fit_month_b(ctx, Z, P, days, c0, kind, a) -> dict` (поля `r_walk.fit_month` + neff, age; c, m, θ — по дням);
- `walk(kind, ctx=None, Z=None, positions=None, work=None) -> [(a, b, dict)]` (work — имя подкаталога WORK для возобновления по месяцам); `assemble(kind, ctx, parts) -> DataFrame` (`r_walk.assemble` + neff, age); `run(kind)` — счёт и запись (отказ без регистрации id).
Запуск: python3 -W ignore -m models_v2.s18.wb_walk --run sim|perm|rec  (только после «зарегистрировано»; проверки — `wb_chk`)."""
from __future__ import annotations

import hashlib
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models_v2.s18 import cm_feat as CF
from models_v2.s18 import cm_walk as CW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import wb_core as K

torch.set_num_threads(1)
IDS = {"sim": "W1-B1", "perm": "W1-B1a", "rec": "W1-B1b"}
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data/regen/harj_struct/W1/B"
WORK = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w1/b/work")
_B: dict = {}


def base() -> dict:
    if not _B:
        x, gap, D = CW.inputs("CK")
        feat = CF.load_feat()
        _B.update(x=x, gap=gap, D=D, feat=feat, Z=K.state_of(x, feat), lv=RL.level_arrays("CK", D, x))
        _B["ctx"] = W.Ctx("CK", D, _B["lv"], x, gap)
    return _B


def ctx_with(D=None) -> W.Ctx:
    b = base()
    return b["ctx"] if D is None else W.Ctx("CK", D, b["lv"], b["x"], b["gap"])


def _lnf(ctx, th, sel):
    V = ctx.view(sel)
    return RL.ln_f(torch.as_tensor(RL.predict_lnc([th], V, K.ARCH)), V).numpy()


def _check_order(ctx, P) -> None:
    tp = np.asarray(ctx.x["t_plus"], "datetime64[ns]")[np.asarray(P)]
    if len(tp) > 1 and not (tp[1:] > tp[:-1]).all():
        raise SystemExit("пул не упорядочен строго по t⁺ — вид rec не определён")


def _choose(ctx, Z, P, kind: str, a: int) -> dict:
    G = {lam: [] for lam in W.LAMS}
    for bi, (T, Vb) in enumerate(W.blocks(P), start=1):
        base_g = float(RL.ell(ctx.rv[Vb], ctx.lnf0[Vb]).mean())
        if kind == "unif":                       # одна память на блок: путь `r_walk.choose` побитно
            lf = K.local_fit(ctx, Z, T, -1, kind, (a, bi, -1), W.LAMS)
            for lam in W.LAMS:
                G[lam].append(float(RL.ell(ctx.rv[Vb], _lnf(ctx, lf["theta"][lam], Vb)).mean()) - base_g)
            continue
        ell = {lam: np.empty(len(Vb)) for lam in W.LAMS}
        for i, j in enumerate(Vb):
            lf = K.local_fit(ctx, Z, T, int(j), kind, (a, bi, int(j)), W.LAMS)
            for lam in W.LAMS:
                ell[lam][i] = RL.ell(ctx.rv[[j]], _lnf(ctx, lf["theta"][lam], [int(j)]))[0]
        for lam in W.LAMS:
            G[lam].append(float(ell[lam].mean()) - base_g)
    return G


def fit_month_b(ctx, Z, P, days, c0, kind: str, a: int) -> dict:
    nan, nd = float("nan"), len(days)
    out = dict(active=False, lam=nan, w=(nan,) * 3, G=np.full((3, W.NB), nan), c=nan, m=nan, n_train=len(P), theta=np.zeros(RL.n_par(K.ARCH)),
               C=np.asarray(c0, float).copy(), neff=np.full(nd, nan), age=np.full(nd, nan))
    if len(P) < W.MIN_POOL:
        return out
    _check_order(ctx, P)
    G = _choose(ctx, Z, P, kind, a)
    lam, w = W.decide(G, "blocks")
    out.update(active=True, lam=lam, w=tuple(w[k] for k in W.LAMS))
    for i, k in enumerate(W.LAMS):
        out["G"][i, W.NB - len(G[k]):] = G[k]
    lams = [lam] if lam > 0.0 else []
    if kind == "unif":                           # путь `r_walk.fit_month` побитно
        lf = K.local_fit(ctx, Z, P, -1, kind, (a, 0, -1), lams)
        out.update(c=lf["c"], m=lf["m"], neff=np.full(nd, lf["neff"]), age=np.full(nd, lf["age"]))
        if lam > 0.0:
            th = lf["theta"][lam]
            out.update(theta=np.mean([th], axis=0), C=np.exp(RL.predict_lnc([th], ctx.view(days), K.ARCH)))
        return out
    c, m, th = np.full(nd, nan), np.full(nd, nan), np.zeros((nd, RL.n_par(K.ARCH)))
    for i, d in enumerate(np.asarray(days)):
        lf = K.local_fit(ctx, Z, P, int(d), kind, (a, 0, int(d)), lams)
        c[i], m[i], out["neff"][i], out["age"][i] = lf["c"], lf["m"], lf["neff"], lf["age"]
        if lam > 0.0:
            th[i] = lf["theta"][lam]
            out["C"][i] = np.exp(RL.predict_lnc([th[i]], ctx.view([int(d)]), K.ARCH))[0]
    out.update(c=c, m=m, theta=th)
    return out


def code_key() -> str:
    h = hashlib.sha256()
    for n in ("wb_core", "wb_walk", "r_loss", "r_walk", "r_walk_ctx"):
        h.update((Path(__file__).parent / (n + ".py")).read_bytes())
    return h.hexdigest()[:12]


def walk(kind: str, ctx=None, Z=None, positions=None, work=None) -> list:
    ctx = ctx_with() if ctx is None else ctx
    Z, out, c8 = base()["Z"] if Z is None else Z, [], ctx.x["C"].to_numpy(float)
    for a, b in W.month_bounds(ctx):
        if positions is not None and a not in positions:
            continue
        f = None if work is None else WORK / str(work) / ("m%03d.pkl" % a)
        if f is not None and f.exists():
            out.append((a, b, pickle.loads(f.read_bytes())))
            continue
        t0 = time.time()
        res = fit_month_b(ctx, Z, RL.pool_of(K.ARCH, ctx.D, ctx.x, a), ctx.dp[a:b], c8[a:b], kind, a)
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(pickle.dumps(res))
        print("%s %s: пар %d, %.1f с" % (kind, pd.Timestamp(ctx.x["d"].iloc[a]).date(), res["n_train"], time.time() - t0), flush=True)
        out.append((a, b, res))
    return out


def assemble(kind: str, ctx, parts: list) -> pd.DataFrame:
    df = W.assemble("rck", ctx, parts)
    n = len(df)
    ne, ag = np.full(n, np.nan), np.full(n, np.nan)
    for a, b, r in parts:
        ne[a:b], ag[a:b] = r["neff"], r["age"]
    return df.assign(neff=ne, age=ag)


def run(kind: str) -> pd.DataFrame:
    from models_v2.s18 import w1_reg
    w1_reg.require("B", IDS[kind])
    ctx = ctx_with()
    df = assemble(kind, ctx, walk(kind, ctx, work="%s_%s" % (kind, code_key())))
    p = OUT_DIR / (IDS[kind] + ".parquet")
    if p.exists():
        raise SystemExit("%s: уже существует — перезапись отказана" % p)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / (IDS[kind] + ".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(p)
    return df


if __name__ == "__main__":
    if "--run" in sys.argv:
        k, t0 = sys.argv[sys.argv.index("--run") + 1], time.time()
        if k not in IDS:
            raise SystemExit("вид: sim | perm | rec")
        print("%s: записано %d строк, %.0f с" % (IDS[k], len(run(k)), time.time() - t0))
    else:
        raise SystemExit("укажите --run sim|perm|rec (проверки — python3 -m models_v2.s18.wb_chk --all)")
