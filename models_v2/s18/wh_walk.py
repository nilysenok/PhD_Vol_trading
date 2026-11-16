"""W2-H: помесячный проход шести рядов под процедурой R, слои X1 и W5-G над C^H = cfg8·e^ψ (карточка, разд. «Формула», «Ряды»); образец — `wa_walk`.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Код `r_*`, `cm_*`, `wa_*` не правится (импорт). Протокол = S-RCK (`r_walk`): переоценка в первый торговый день D, пул P (t⁺ ≤ D),
|P| ≥ 630, Λ = {0; 1e-1; 1e-2; 1e-3}, блоки по 126, T_b — пары раньше V_b, «2 из 3», ничья — больший λ; c, m — по T_b (финал — по P); G — обычная QLIKE уровня F^fr.
Вспомогательные выборки подгонки на T — сессии [2017-01-03; cut(T)], cut(T) = max t⁺ в T (все M10-цели завершены до границы обучения).
Маска пар `okp` (K1 с target_date = d) — общая для всех рядов: пары без неё вне пулов, в день прогноза C := cfg8.
Ряды: `REFIT` (id → вид, μ, уровень) — переобучаемые; `FROZEN` (id → режим) — θ, λ*, активность W2-H1 по месяцам без переобучения: off — κ₀ := 0, perm — бары дня переставлены.
API: `env(st=None, ctx=None) -> Env`; `cut_sessions(E, T)`; `fit_set(E, rid, T, lam, c, m)`; `choose(E, rid, P)`; `fit_month(E, rid, P, days, c0)`; `frozen_month(E, rid, r1, days, c0)`;
`walk(E, rid, positions=None, work=None, parts1=None)`; `assemble(E, rid, parts)`; `run(rid, write=True)` — только после регистрации (`w1_reg.require`).
Запуск (после «зарегистрировано»): python3 -W ignore -m models_v2.s18.wh_walk --run ID [--part K/N]"""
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
from models_v2.s18 import wh_data as WD
from models_v2.s18 import wh_model as WM

torch.set_num_threads(1)
REFIT = {"W2-H1": ("dyn", 0.5, "k1"), "W2-H1a": ("stat", 0.5, "k1"), "W2-H1b": ("dyn", 0.0, "k1"), "W2-H1e": ("dyn", 0.5, "rvp")}
FROZEN = {"W2-H1c": "off", "W2-H1d": "perm"}
IDS = tuple(REFIT) + tuple(FROZEN)
NAMES = {"dyn": ("a0", "a1", "k0", "b1", "nu", "phN", "cN", "cA"), "stat": ("nu", "b", "bA", "cN", "cA")}
OUT_DIR = WD.ROOT / "data/regen/harj_struct/W2/H"
PART = OUT_DIR / "_part"
AUX0 = pd.Timestamp("2017-01-03")


class Env:
    def __init__(self, st: dict, ctx):
        self.st, self.ctx = st, ctx
        self.pos_d = st["dates"].get_indexer(pd.DatetimeIndex(ctx.x["d"]))
        if (self.pos_d < 0).any():
            raise SystemExit("wh_walk: день d пары вне склада")
        self.okp = np.isfinite(st["k1"][self.pos_d]) & (st["k1"][self.pos_d] > 0)
        self.s0 = int(np.searchsorted(st["dates"], AUX0))
        self.tp = pd.DatetimeIndex(ctx.x["t_plus"])


def env(st=None, ctx=None) -> Env:
    return Env(WD.load() if st is None else st, RC.make_ctx("CK") if ctx is None else ctx)


def cut_sessions(E: Env, T) -> np.ndarray:
    """Сессии вспомогательной задачи подгонки на T: [2017-01-03; max t⁺ в T]."""
    cut = E.tp[np.asarray(T)].max()
    return np.arange(E.s0, int(np.searchsorted(E.st["dates"], cut, side="right")))


def fit_set(E: Env, rid: str, T, lam: float, c: float, m: float) -> list:
    kind, mu, ref = REFIT[rid]
    T = np.asarray(T)
    idx = cut_sessions(E, T) if mu > 0 else np.unique(E.pos_d[T])
    B = WM.Batch(E.st, idx, ref)
    pos = np.searchsorted(idx, E.pos_d[T])
    if not np.array_equal(idx[pos], E.pos_d[T]):
        raise SystemExit("wh_walk: день пары обучения вне выборки сессий")
    return WM.fit(B, kind, mu, E.ctx.view(T), pos, lam, c, m)


def predict(E: Env, rid: str, th, days, mode: str = "") -> np.ndarray:
    """ψ дней прогноза (позиции окна M) параметрами th; mode: '' | off | perm."""
    kind, _, ref = REFIT["W2-H1" if rid in FROZEN else rid]
    th = np.asarray(th, float).copy()
    if mode == "off":
        th[2] = 0.0
    return WM.psi_of(th, WM.Batch(E.st, E.pos_d[np.asarray(days)], ref, perm=mode == "perm"), kind)


def choose(E: Env, rid: str, P) -> tuple:
    ctx, G = E.ctx, {lam: [] for lam in RW.LAMS}
    for T, Vb in RW.blocks(P):
        c, m = RL.clip_stats(ctx.x0, T)
        VV = ctx.view(Vb)
        base = float(RL.ell(ctx.rv[Vb], ctx.lnf0[Vb]).mean())
        for lam in RW.LAMS:
            runs = fit_set(E, rid, T, lam, c, m)
            psi = predict(E, rid, runs[WM.pick(runs)][0], Vb)
            lnf = RL.ln_f(torch.log(VV.c8) + torch.as_tensor(psi), VV).numpy()
            G[lam].append(float(RL.ell(ctx.rv[Vb], lnf).mean()) - base)
    lam, w = RW.decide(G, "blocks")
    return lam, w, G


def _out(n_par: int, P, days, c0, n0: int) -> dict:
    nan = float("nan")
    return dict(active=False, lam=nan, w=(nan,) * 3, G=np.full((3, RW.NB), nan), c=nan, m=nan, n_train=len(P), n_excl=n0 - len(P), theta=np.zeros(6),
                th=np.zeros(n_par), th_starts=np.zeros((3, n_par)), f_starts=np.full(3, nan), sel=-1, C=np.asarray(c0, float).copy(),
                C_starts=np.tile(np.asarray(c0, float), (3, 1)))


def fit_month(E: Env, rid: str, P, days, c0) -> dict:
    kind = REFIT[rid][0]
    n0, P = len(P), np.asarray(P)[E.okp[np.asarray(P)]]
    out = _out(WM.KINDS[kind], P, days, c0, n0)
    if len(P) < RW.MIN_POOL:
        return out
    lam, w, G = choose(E, rid, P)
    c, m = RL.clip_stats(E.ctx.x0, P)
    out.update(active=True, lam=lam, w=tuple(w[k] for k in RW.LAMS), c=c, m=m)
    for i, k in enumerate(RW.LAMS):
        out["G"][i, RW.NB - len(G[k]):] = G[k]
    if lam > 0.0:
        runs = fit_set(E, rid, P, lam, c, m)
        days, ok = np.asarray(days), E.okp[np.asarray(days)]
        Cs = np.array([np.where(ok, np.asarray(c0, float) * np.exp(predict(E, rid, x, days)), np.asarray(c0, float)) for x, _ in runs])
        k = WM.pick(runs)
        out.update(th=runs[k][0].copy(), th_starts=np.array([x for x, _ in runs]), f_starts=np.array([f for _, f in runs]), sel=k, C=Cs[k].copy(), C_starts=Cs)
    return out


def frozen_month(E: Env, rid: str, r1: dict, days, c0) -> dict:
    """W2-H1c / W2-H1d: параметры месяца W2-H1 (r1), без переобучения."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in r1.items()}
    c0 = np.asarray(c0, float)
    out["C"], out["C_starts"] = c0.copy(), np.tile(c0, (3, 1))
    if r1["active"] and r1["lam"] > 0.0:
        days, ok = np.asarray(days), E.okp[np.asarray(days)]
        out["C"] = np.where(ok, c0 * np.exp(predict(E, rid, r1["th"], days, FROZEN[rid])), c0)
        out["C_starts"] = np.array([np.where(ok, c0 * np.exp(predict(E, rid, x, days, FROZEN[rid])), c0) for x in r1["th_starts"]])
    return out


def code_key() -> str:
    h = hashlib.sha256()
    for n in ("r_loss", "r_walk", "wh_data", "wh_model", "wh_walk"):
        h.update((Path(__file__).parent / (n + ".py")).read_bytes())
    return h.hexdigest()[:12]


def _save(path: Path, res: dict) -> None:
    """Кэш месяца — только в каталог `work`, переданный вызывающим (`run`: `W2/H/_part/<id>_<код>`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(res))


def walk(E: Env, rid: str, positions=None, work=None, parts1=None, quiet: bool = False) -> list:
    ctx, out, c8 = E.ctx, [], E.ctx.x["C"].to_numpy(float)
    p1 = None if parts1 is None else {a: r for a, _, r in parts1}
    for a, b in RW.month_bounds(ctx):
        if positions is not None and a not in positions:
            continue
        f = None if work is None else Path(work) / ("m%03d.pkl" % a)
        if f is not None and f.exists():
            out.append((a, b, pickle.loads(f.read_bytes())))
            continue
        t0 = time.time()
        if rid in FROZEN:
            res = frozen_month(E, rid, p1[a], ctx.dp[a:b], c8[a:b])
        else:
            res = fit_month(E, rid, RL.pool_of("CK", ctx.D, ctx.x, a), ctx.dp[a:b], c8[a:b])
        if f is not None:
            _save(f, res)
        if not quiet:
            print("%s %s: пар %d, %.0f с" % (rid, pd.Timestamp(ctx.x["d"].iloc[a]).date(), res["n_train"], time.time() - t0), flush=True)
        out.append((a, b, res))
    return out


def assemble(E: Env, rid: str, parts: list) -> pd.DataFrame:
    kind, n = REFIT["W2-H1" if rid in FROZEN else rid][0], len(E.ctx.x)
    df = RW.assemble("rck", E.ctx, parts)
    df = df.drop(columns=RW.names("CK"))
    nm = NAMES[kind]
    ex = {k: np.zeros(n) for k in nm}
    ex.update(sel=np.full(n, -1), n_excl=np.zeros(n, int), ok_day=E.okp.astype(int))
    Cs = np.zeros((3, n))
    for a, b, r in parts:
        for i, k in enumerate(nm):
            ex[k][a:b] = r["th"][i]
        ex["sel"][a:b], ex["n_excl"][a:b], Cs[:, a:b] = r["sel"], r["n_excl"], r["C_starts"]
    for i in range(3):
        ex["C_start%d" % i] = Cs[i]
    return pd.concat([df, pd.DataFrame(ex)], axis=1)


def run(rid: str, write: bool = True, part: tuple | None = None) -> pd.DataFrame | None:
    from models_v2.s18 import w1_reg
    w1_reg.require("H", rid)
    E = env()
    starts = [a for a, _ in RW.month_bounds(E.ctx)]
    pos = None if part is None else [a for i, a in enumerate(starts) if i % part[1] == part[0]]
    parts1 = None
    if rid in FROZEN:
        w1 = PART / ("W2-H1_%s" % code_key())
        if not all((w1 / ("m%03d.pkl" % a)).exists() for a in starts):
            raise SystemExit("%s: нет всех месяцев W2-H1 (%s) — сначала W2-H1" % (rid, w1))
        parts1 = walk(E, "W2-H1", work=w1, quiet=True)
    parts = walk(E, rid, positions=pos, work=PART / ("%s_%s" % (rid, code_key())), parts1=parts1)
    if part is not None:
        return None
    df = assemble(E, rid, parts)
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
        if v not in IDS:
            raise SystemExit("--run: id ∈ %s" % list(IDS))
        pt = None
        if "--part" in sys.argv:
            k, n = sys.argv[sys.argv.index("--part") + 1].split("/")
            pt = (int(k), int(n))
        r = run(v, part=pt)
        print("%s: %s, %.0f с" % (v, "часть %d/%d посчитана" % pt if r is None else "записано %d строк" % len(r), time.time() - t0))
    else:
        raise SystemExit("укажите --run ID [--part K/N]; проверки — models_v2.s18.wh_chk --all")
