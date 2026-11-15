"""S-RR, лист RR-CORE (`S_RR_SPEC.md` разд. 3, 4, 9): проход рядов S-RRK, S-RRKl, S-RRKp (форма C-K) и S-RRD (форма C-D) под процедурой R с другой ЦЕЛЬЮ ОБУЧЕНИЯ.
Только импорт `r_walk`, `r_walk_ctx`, `r_loss`, `cm_walk`, `rd_walk`: у ctx цель в `Data.rv` (потеря обучения, x0, c, m), а `ctx.rv` = реальная RV (валидация блоков, `r_walk.choose`); признаки `Data` те же, что у S-RCK.
Слои X1, W5 в `assemble` — над реальной RV (`x["rv"]`). Модуль ничего не пишет в `data/regen` и ничего не регистрирует; прогон и запись — лист RR-RUN.
API: `KINDS` (rrk/rrkl/rrkp/rrd -> (форма, потеря, правило)); `base()` — кэш входов; `target_of(kind, D)`; `ctx_of(kind, D=None, target=None)` (rrkp — только с D; `target` — подмена цели для вложений Н1–Н3);
`month_p(a, b, target=None)` — месяц S-RRKp (свой ctx на дату переоценки D = x.d[a], только закрытые сессии t ≤ D); `walk(kind, positions=None, work=None, target=None) -> [(a, b, dict)]`; `assemble(kind, parts) -> DataFrame` (как `r_walk.assemble` / `rd_walk.assemble`).
Запуск: python3 -W ignore -m models_v2.s18.rr_walk --check-nest | --check-pit | --check"""
from __future__ import annotations

import copy
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401  (torch раньше lightgbm / xgboost — класс № 152)

from models_v2.s18 import cm_walk as CW
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import rd_walk as RDW
from models_v2.s18 import rr_data as RR
from models_v2.s18.r_walk_ctx import Ctx

torch.set_num_threads(1)
KINDS = {"rrk": ("CK", "R", "blocks"), "rrkl": ("CK", "R", "blocks"), "rrkp": ("CK", "R", "blocks"), "rrd": ("CD", "R")}
_B: dict = {}


def base() -> dict:
    """Входы S-RCK (окно M, gap, Data, уровень) и склад RR — один раз на процесс."""
    if not _B:
        x, gap, D = CW.inputs("CK")
        _B.update(x=x, gap=gap, D=D, lv=RL.level_arrays("CK", D, x), days=RR.load())
    return _B


def target_of(kind: str, D=None) -> np.ndarray:
    b = base()
    if kind == "rrkp":
        if D is None:
            raise ValueError("rrkp: нужна дата переоценки D")
        return RR.perm_target(b["x"], b["days"], D)
    t = RR.targets(b["x"], b["days"])
    if kind in ("rrk", "rrd"):
        return t["rv_star"]
    if kind == "rrkl":
        return t["rv_l"]
    raise ValueError(kind)


def ctx_of(kind: str, D=None, target=None) -> Ctx:
    """Цель обучения — в Data.rv (x0 = цель/F(0)); затем ctx.rv := x.rv — валидация блоков по обычной RV."""
    b = base()
    Dat = copy.copy(b["D"])
    Dat.rv = target_of(kind, D) if target is None else np.asarray(target, float)
    ctx = Ctx("CK", Dat, b["lv"], b["x"], b["gap"])
    ctx.rv = b["x"]["rv"].to_numpy(float)
    return ctx


def month_p(a: int, b: int, target=None) -> dict:
    """Месяц S-RRKp: свой контекст на дату переоценки D = x.d[a]; боевой `r_walk.fit_month`."""
    x = base()["x"]
    ctx = ctx_of("rrkp", D=pd.Timestamp(x["d"].iloc[a]), target=target)
    return W.fit_month(ctx, RL.pool_of("CK", ctx.D, ctx.x, a), ctx.dp[a:b], x["C"].to_numpy(float)[a:b], "R", "blocks")


def _walk_p(positions, work) -> list:
    out = []
    for a, b in W.month_bounds(ctx_of("rrk")):
        if positions is not None and a not in positions:
            continue
        f = None if work is None else Path(work) / ("m%03d.pkl" % a)
        if f is not None and f.exists():
            out.append((a, b, pickle.loads(f.read_bytes())))
            continue
        res = month_p(a, b)
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(pickle.dumps(res))
        print("rrkp %s: пар %d, λ* %s" % (pd.Timestamp(base()["x"]["d"].iloc[a]).date(), res["n_train"], res["lam"]), flush=True)
        out.append((a, b, res))
    return out


def walk(kind: str, positions=None, work=None, target=None) -> list:
    if kind == "rrkp":
        return _walk_p(positions, work)
    ctx = ctx_of(kind, target=target)
    if kind == "rrd":
        return RDW.walk("rcd", ctx, positions, work, spec=KINDS[kind])
    return W.walk_variant(kind, ctx, positions, work, spec=KINDS[kind])


def assemble(kind: str, parts: list) -> pd.DataFrame:
    ctx = ctx_of("rrk")
    if kind == "rrd":
        return RDW.assemble("rcd", ctx, parts, spec=KINDS[kind])
    return W.assemble("rck", ctx, parts)


if __name__ == "__main__":
    from models_v2.s18 import rr_walk_chk as K
    sys.exit(K.main(sys.argv[1:]))
