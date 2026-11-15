"""W1-C (Ж-274; карточка `docs/otchety/harj_struct/W1/C/CARD.md`): бэггинг процедуры R по блокам закрытой истории (S-RCK-BAG) и контроли W1-C1a / W1-C1b, диагностика W1-C1m.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории; не независимое подтверждение. S-RCK не заменяется.
Только импорт `r_walk`, `r_walk_ctx`, `r_loss`, `w1_reg` (без правок): член b — процедура R S-RCK, где обучающие множества T_k (блоки `r_walk.blocks` на исходном P) и P расширены
E_b(S) = repeat(S, w_b[S]), w_b — Poisson(1) на блоках g(j) = ⌊j / 21⌋ позиций окна M, `default_rng((20261115, b))`, одни на все месяцы; V_k — исходные, невзвешенные; |E_b(T_k)| < 126 ⇒ G := +∞.
ln C^bag = ln cfg8 + (1/B)·Σ_b (ln C_b − ln cfg8) (= геометрическое среднее; член с θ = 0 даёт ровно 0 ⇒ неактивный месяц — cfg8 побитно). Слои X1, W5 — `r_walk.assemble` без правок.
Контроли: s_D = mean_{j∈P}[ln C^bag(x_j) − ln C^rck(x_j)] (параметры месяца D, признаки пар пула, без RV); W1-C1a: C^bag·e^{−s_D}; W1-C1b: C^rck·e^{s_D} (C^rck, θ^rck — сохранённый `R/rck.parquet`).
API: `B`, `L`, `SEED`, `NG`; `weights(b, n) -> w по позициям` (b = 0 — все веса 1, вложение); `expand(S, w)`; `choose_member(ctx, P, w)`; `fit_member(ctx, P, days, c0, w)` (формат `r_walk.fit_month`);
`month(ctx, a, b, rk, members)` -> dict(C, s, res, active, n_train); `walk(ctx, rk, members, positions, cache)`; `frames(ctx, rk, parts) -> ({id: DataFrame}, ряды членов)`; `members_frame(ctx, parts)`; `run(write)` — после регистрации.
Выходы (после регистрации): `data/regen/harj_struct/W1/C/{W1-C1,W1-C1a,W1-C1b,W1-C1m}.parquet` (d, t_plus, rv, F / loss) и `members/W1-C1_members.parquet`. Проверки — `wc_chk.py`.
Запуск: python3 -W ignore -m models_v2.s18.wc_walk --run (через w1_queue) | --check (= wc_chk --all)"""
from __future__ import annotations

import torch  # noqa: F401  (первым: класс № 152)

import hashlib
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import w1_reg as WR

torch.set_num_threads(1)
B, L, SEED, NG = 25, 21, 20261115, 105
IDS = ("W1-C1", "W1-C1a", "W1-C1b", "W1-C1m")
ROOT = WR.ROOT
OUT = ROOT / "data/regen/harj_struct/W1/C"
SP = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w1/c")
RCK = ROOT / "data/regen/harj_struct/R/rck.parquet"
NAMES = W.names("CK")


def weights(b: int, n: int = 2198) -> np.ndarray:
    if n > NG * L:
        raise ValueError("позиций %d больше %d блоков × %d" % (n, NG, L))
    if b == 0:
        return np.ones(n, np.int64)
    return np.random.default_rng((SEED, b)).poisson(1.0, NG)[np.arange(n) // L]


def expand(S, w) -> np.ndarray:
    S = np.asarray(S)
    return np.repeat(S, np.asarray(w)[S])


def choose_member(ctx, P, w) -> tuple:
    """Как `r_walk.choose(ctx, P, "R", "blocks")`, но обучение блока — на E_b(T_k); валидация V_k — исходная."""
    G = {lam: [] for lam in W.LAMS}
    for T, Vb in W.blocks(P):
        Te = expand(T, w)
        if len(Te) < W.VAL:
            for lam in W.LAMS:
                G[lam].append(math.inf)
            continue
        c, m, VT, VV = *W.stats_of(ctx.x0_train, Te, "R"), ctx.view_train(Te), ctx.view(Vb)
        base = float(RL.ell(ctx.rv[Vb], ctx.lnf0[Vb]).mean())
        for lam in W.LAMS:
            th = RL.fit_r(VT, "CK", lam, c, m, "R", corr=ctx.corr(Te))
            lnf = RL.ln_f(torch.as_tensor(RL.predict_lnc(th, VV, "CK")), VV).numpy()
            G[lam].append(float(RL.ell(ctx.rv[Vb], lnf).mean()) - base)
    lam, wl = W.decide(G, "blocks")
    return lam, wl, G


def fit_member(ctx, P, days, c0, w) -> dict:
    """Формат `r_walk.fit_month`; при w ≡ 1 — тот же расчёт (проверка вложения в `wc_chk`)."""
    nan = float("nan")
    out = dict(active=False, lam=nan, w=(nan,) * 3, G=np.full((3, W.NB), nan), c=nan, m=nan, n_train=len(P), n_eff=0, theta=np.zeros(RL.n_par("CK")), C=np.asarray(c0, float).copy())
    if len(P) < W.MIN_POOL:
        return out
    lam, wl, G = choose_member(ctx, P, w)
    Pe = expand(P, w)
    c, m = W.stats_of(ctx.x0_train, Pe, "R") if len(Pe) else (nan, nan)
    out.update(active=True, lam=lam, w=tuple(wl[k] for k in W.LAMS), c=c, m=m, n_eff=len(Pe))
    for i, k in enumerate(W.LAMS):
        out["G"][i, W.NB - len(G[k]):] = G[k]
    if lam > 0.0:
        th = RL.fit_r(ctx.view_train(Pe), "CK", lam, c, m, "R", corr=ctx.corr(Pe))
        out.update(theta=np.mean(th, axis=0), C=np.exp(RL.predict_lnc(th, ctx.view(days), "CK")))
    return out


def _dev_pool(theta, lam, VP) -> np.ndarray:
    """ln C(x_j) − ln cfg8_j на парах пула при параметрах месяца; θ = 0 (λ* = 0 или NaN) — ровно 0."""
    if not (lam > 0.0):
        return np.zeros(len(VP.sel))
    return RL.lnc_of(torch.as_tensor(np.asarray(theta, float)), VP, "CK").numpy() - np.log(VP.c8.numpy())


def bag_c(Cs, c0) -> tuple:
    """(C^bag = cfg8·exp(mean_b(ln C_b − ln cfg8)), MC-ошибка sd_b ln C_b / √B); член, равный cfg8, даёт ровно 0."""
    c0 = np.asarray(c0, float)
    dev = np.mean([np.log(C) - np.log(c0) for C in Cs], axis=0)
    return c0 * np.exp(dev), np.std([np.log(C) for C in Cs], axis=0) / math.sqrt(len(Cs))


def month(ctx, a: int, b: int, rk: pd.DataFrame, members=range(1, B + 1)) -> dict:
    P, c0 = RL.pool_of("CK", ctx.D, ctx.x, a), ctx.x["C"].to_numpy(float)[a:b]
    res = [fit_member(ctx, P, ctx.dp[a:b], c0, weights(k, len(ctx.x))) for k in members]
    C, mc = bag_c([r["C"] for r in res], c0)
    act, s = bool(res[0]["active"]), 0.0
    if act:
        VP = ctx.view(P)
        th_rck = rk[NAMES].to_numpy(float)[a]
        s = float(np.mean(np.mean([_dev_pool(r["theta"], r["lam"], VP) for r in res], axis=0) - _dev_pool(th_rck, float(rk["lam"].iloc[a]), VP)))
    return dict(C=C, s=s, res=res, active=act, n_train=len(P), mc=mc)


def code_key() -> str:
    h = hashlib.sha256()
    for n in ("r_loss", "r_walk", "wc_walk"):
        h.update((Path(__file__).parent / (n + ".py")).read_bytes())
    return h.hexdigest()[:12]


def walk(ctx, rk, members=range(1, B + 1), positions=None, cache: bool = False) -> list:
    """cache = True — кэш месяцев в scratchpad `w1/c/_part/<ключ кода>_<члены>/` (возобновление счёта)."""
    out, key = [], "%s_%s" % (code_key(), "-".join(map(str, members)))
    for a, b in W.month_bounds(ctx):
        if positions is not None and a not in positions:
            continue
        f = SP / "_part" / key / ("m%03d.pkl" % a) if cache else None
        if f is not None and f.exists():
            out.append((a, b, pickle.loads(f.read_bytes())))
            continue
        t0, r = time.time(), month(ctx, a, b, rk, members)
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(pickle.dumps(r))
        print("wc %s: пар %d, членов %d, %.0f с" % (pd.Timestamp(ctx.x["d"].iloc[a]).date(), r["n_train"], len(r["res"]), time.time() - t0), flush=True)
        out.append((a, b, r))
    return out


def _part(r: dict, C) -> dict:
    nan = float("nan")
    th = np.mean([m["theta"] for m in r["res"]], axis=0)
    return dict(active=r["active"], lam=nan, w=(nan,) * 3, G=np.full((3, W.NB), nan), c=nan, m=nan, n_train=r["n_train"], theta=th, C=C)


def frames(ctx, rk: pd.DataFrame, parts: list) -> tuple:
    """-> ({W1-C1, W1-C1a, W1-C1b (слои над своим C), W1-C1m (loss — средняя по членам QLIKE рядов F_b)}, ряды членов)."""
    crk = rk["C"].to_numpy(float)
    out = {}
    for i, fC in (("W1-C1", lambda a, b, r: r["C"]), ("W1-C1a", lambda a, b, r: r["C"] * np.exp(-r["s"])), ("W1-C1b", lambda a, b, r: crk[a:b] * np.exp(r["s"]))):
        df = W.assemble("rck", ctx, [(a, b, _part(r, fC(a, b, r))) for a, b, r in parts])
        n = len(df)
        s, sh, mc = np.zeros(n), np.zeros(n), np.zeros(n)
        for a, b, r in parts:
            s[a:b] = r["s"]
            sh[a:b] = np.mean([m["lam"] > 0.0 for m in r["res"]])
            mc[a:b] = r["mc"]
        df["s_D"], df["share_adm"], df["mc_se"] = s, sh, mc
        out[i] = df.drop(columns=[c for c in df.columns if c.startswith(("w_", "G_")) or c in ("lam", "c", "m")])
    mem = members_frame(ctx, parts)
    loss = mem.groupby("pos")["loss"].mean().to_numpy()
    base = out["W1-C1"][["d", "t_plus", "rv"]].copy()
    base["loss"] = loss
    out["W1-C1m"] = base
    return out, mem


def members_frame(ctx, parts: list) -> pd.DataFrame:
    nb, rows = len(parts[0][2]["res"]), []
    for k in range(nb):
        df = W.assemble("rck", ctx, [(a, b, r["res"][k]) for a, b, r in parts])
        df["loss"] = RL.ell(df["rv"].to_numpy(float), np.log(df["F"].to_numpy(float)))
        df["member"], df["pos"] = k + 1, np.arange(len(df))
        rows.append(df[["d", "t_plus", "rv", "pos", "member", "C", "F", "loss", "lam", "c", "m"] + NAMES])
    return pd.concat(rows, ignore_index=True)


def guard(write: bool = True) -> None:
    """Отказ ДО счёта и записи: строки W1-C* не в реестре (реестр до прогона) или выходы уже есть (без перезаписи)."""
    for i in IDS:
        WR.require("C", i)
    have = sorted(p.name for p in OUT.rglob("*") if p.is_file()) if OUT.exists() else []
    if write and have:
        raise SystemExit("W1/C: выходы уже есть %s — перезапись отказана" % have)


def run(write: bool = True) -> dict:
    guard(write)
    ctx, rk = W.make_ctx("CK"), pd.read_parquet(RCK)
    parts = walk(ctx, rk, cache=True)
    fr, mem = frames(ctx, rk, parts)
    if write:
        (OUT / "members").mkdir(parents=True, exist_ok=True)
        tmp = OUT / "members" / "W1-C1_members.parquet.tmp"
        mem.to_parquet(tmp, index=False)
        tmp.replace(OUT / "members" / "W1-C1_members.parquet")
        for i, df in fr.items():
            t = OUT / (i + ".parquet.tmp")
            df.to_parquet(t, index=False)
            t.replace(OUT / (i + ".parquet"))
    return fr


if __name__ == "__main__":
    if "--run" in sys.argv:
        t0 = time.time()
        print("W1-C: записано %s, %.0f с" % (sorted(run()), time.time() - t0))
    elif "--check" in sys.argv:
        from models_v2.s18 import wc_chk
        sys.exit(wc_chk.main(["--all"]))
    else:
        raise SystemExit("укажите --run или --check")
