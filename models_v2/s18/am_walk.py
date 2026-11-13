"""S-AM-SYN (Ж-268; `docs/otchety/harj_struct/S_AM_SPEC.md` разд. 2, 4, 8, 10): помесячный проход четырёх рядов S-AM / S-AMT / S-AMX / S-AMP по протоколу R.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Протокол — без правок `r_walk`, `r_loss`, `cm_model`, `cm_layers`: S-AM, S-AMT, S-AMP — `r_walk.walk_variant(spec=("CK","R","blocks"))` на `Ctx("CK", D_kind, level_arrays, x, gap)`;
S-AMX — тот же месяц (пул `r_loss.pool_of`, блоки `r_walk.blocks`, c, m `r_loss.clip_stats`, правило `r_walk.decide`, включение 630) с архитектурой CKQ (`am_model.fit_q`); слои X1, W5 — `r_walk.assemble`.
Реальную RV t⁺ модуль читает только при `ctx(kind, rv=None)` (AM-RUN); в AM-SYN всегда `rv` = синтетическая Y, подставленная в окно M до любого вызова слоёв (AM-M15).
Публичное API:
- `KINDS = ("AM", "AMT", "AMX", "AMP")`; `decide`, `blocks` — объекты `r_walk` (тождество проверяется); `inputs()` — окно M и gap (`cm_layers.inputs`); `feat(kind)` — сохранённые признаки без колонки rv (AMX — календарные `CM/feat.parquet`).
- `ctx(kind, rv=None) -> Ctx`: окно M с rv := Y; `D = cm_model.build_data(x, feat)`; колонки c_{t⁺}, p_{t⁺} (метки, в CK не используются) при подставленной Y — NaN; у AMX `ctx.q` = q22 дня d (`am_data`, конечный на D_M).
- `walk(kind, ctx, positions=None, quiet=True) -> DataFrame`: колонки `r_walk.assemble` (+ theta_q у AMX); `positions` — только месяцы с этой позиции начала (проверки).
Запуск: `python3 -W ignore -m models_v2.s18.am_walk --check | --check-pit` (код — `am_syn_chk.py`)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import contextlib
import io
import sys

import numpy as np
import pandas as pd

from models_v2.s18 import am_data as AD
from models_v2.s18 import am_feat as AF
from models_v2.s18 import am_model as AMo
from models_v2.s18 import cm_feat as CF
from models_v2.s18 import cm_layers as CL
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

torch.set_num_threads(1)
KINDS = ("AM", "AMT", "AMX", "AMP")
SPEC = ("CK", "R", "blocks")
decide, blocks = RW.decide, RW.blocks
_cache: dict = {}


def inputs() -> tuple:
    return CL.inputs()


def feat(kind: str) -> pd.DataFrame:
    if ("feat", kind) not in _cache:
        f = CF.load_feat() if kind == "AMX" else pd.read_parquet(AF.FEAT_PATHS[kind])
        _cache[("feat", kind)] = f.drop(columns=["rv"], errors="ignore")
    return _cache[("feat", kind)]


def _q_of(x) -> np.ndarray:
    if "act" not in _cache:
        _cache["act"] = pd.read_parquet(AD.ACT_PATH, columns=["q22"])
    q = _cache["act"]["q22"].to_numpy(float)[_cache["act"].index.get_indexer(pd.DatetimeIndex(x["d"]))]
    if not np.isfinite(q).all():
        raise SystemExit("q22 нефинитен на дате D_M — отказ, без подстановки")
    return q


def ctx(kind: str, rv=None):
    if kind not in KINDS:
        raise SystemExit("am_walk: неизвестный ряд %r" % (kind,))
    if "base" not in _cache:
        _cache["base"] = inputs()
    x0, gap = _cache["base"]
    x = x0.copy()
    if rv is not None:
        rv = np.asarray(rv, float)
        if len(rv) != len(x) or not np.isfinite(rv).all():
            raise SystemExit("am_walk: синтетическая rv — не 2198 конечных значений")
        x["rv"] = rv                                          # до любого вызова слоёв и build_data (AM-M15)
    D = CM.build_data(x, feat(kind))
    if rv is not None:
        D.labc = np.full(len(x), np.nan)
        D.labp = np.full(len(x), np.nan)
    c = RW.Ctx("CK", D, RL.level_arrays("CK", x=x), x, gap)
    if kind == "AMX":
        c.q = _q_of(x)
    return c


def _month_q(c, P, days, c0) -> dict:
    nan, nb = float("nan"), RW.NB
    out = dict(active=False, lam=nan, w=(nan,) * 3, G=np.full((3, nb), nan), c=nan, m=nan, n_train=len(P), theta=np.zeros(AMo.N_PAR), C=np.asarray(c0, float).copy())
    if len(P) < RW.MIN_POOL:
        return out
    G = {lam: [] for lam in RW.LAMS}
    for T, Vb in RW.blocks(P):
        cc, mm = RL.clip_stats(c.x0_train, T)
        VT, VV = c.view_train(T), c.view(Vb)
        base = float(RL.ell(c.rv[Vb], c.lnf0[Vb]).mean())
        for lam in RW.LAMS:
            th = AMo.fit_q(VT, c.q[T], lam, cc, mm)
            lnf = RL.ln_f(AMo.lnc_q(torch.as_tensor(th), VV, c.q[Vb]), VV).numpy()
            G[lam].append(float(RL.ell(c.rv[Vb], lnf).mean()) - base)
    lam, w = RW.decide(G, "blocks")
    cc, mm = RL.clip_stats(c.x0_train, P)
    out.update(active=True, lam=lam, w=tuple(w[k] for k in RW.LAMS), c=cc, m=mm)
    for i, k in enumerate(RW.LAMS):
        out["G"][i, RW.NB - len(G[k]):] = G[k]
    if lam > 0.0:
        th = AMo.fit_q(c.view_train(P), c.q[P], lam, cc, mm)
        out.update(theta=th, C=np.exp(AMo.predict_lnc_q(th, c.view(days), c.q[days])))
    return out


def _walk_q(c, positions) -> pd.DataFrame:
    c8, parts, tq = c.x["C"].to_numpy(float), [], np.full(len(c.x), np.nan)
    for a, b in RW.month_bounds(c):
        if positions is not None and a not in positions:
            continue
        r = _month_q(c, RL.pool_of("CK", c.D, c.x, a), c.dp[a:b], c8[a:b])
        tq[a:b] = r["theta"][6]
        parts.append((a, b, dict(r, theta=r["theta"][:6])))
    df = RW.assemble("rck", c, parts)
    df["theta_q"] = tq
    return df


def walk(kind: str, c, positions=None, quiet: bool = True) -> pd.DataFrame:
    if kind not in KINDS:
        raise SystemExit("am_walk: неизвестный ряд %r" % (kind,))
    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        if kind == "AMX":
            return _walk_q(c, positions)
        return RW.assemble("rck", c, RW.walk_variant("rck", c, positions=positions, spec=SPEC))


def main(argv=None) -> int:
    from models_v2.s18 import am_syn_chk as chk
    cmds = {"--check": chk.check_walk, "--check-pit": chk.check_pit}
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) != 1 or a[0] not in cmds:
        print("usage: python3 -W ignore -m models_v2.s18.am_walk " + " | ".join(cmds))
        return 2
    return chk.run(cmds[a[0]], a[0])


if __name__ == "__main__":
    raise SystemExit(main())
