"""W1 команда D (`docs/otchety/harj_struct/W1/D/CARD.md` разд. 2, 5): проход рядов W1-D1, W1-D1a, W1-D1p (форма C-K) и W1-D1d (форма C-D) под процедурой R с ВХОДОМ C из `wd_feat`.
Только импорт `r_walk`, `r_walk_ctx`, `r_loss`, `rd_walk`, `cm_walk`, `cm_model`: признаки Data — из `wd_feat.features(kind)`, цель Data.rv = x.rv (обычная RV, побитно rck.rv); слои X1, W5 — `r_walk.assemble` над реальной RV.
API: `ROWS` (id → (вид входа, форма)); `NEST` (вложение «вес 1»: nest_ck ≡ S-RCK, nest_cd ≡ S-RCD); `base()`; `ctx_of(kind, x=None)` (x — подмена окна M, только для синтетических проверок);
`walk(row, ctx=None, positions=None, work=None)`; `assemble(row, ctx, parts)`; `code_key()` — sha кода и входов (ключ кэша прохода, Д5); `run(row)` — после регистрации (`w1_reg.require`), запись `data/regen/harj_struct/W1/D/<id>.parquet` с отказом перезаписи.
Запуск: python3 -W ignore -m models_v2.s18.wd_walk --run W1-D1|W1-D1a|W1-D1p|W1-D1d (через `w1_queue`); проверки — `wd_chk.py`."""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch  # noqa: F401  (torch раньше lightgbm / xgboost — класс № 152)

from models_v2.s18 import cm_feat as CF
from models_v2.s18 import cm_layers as L
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18 import rd_walk as RDW
from models_v2.s18 import rr_data as RR
from models_v2.s18 import wd_feat as WF
from models_v2.s18.r_walk_ctx import Ctx

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data/regen/harj_struct/W1/D"
SP = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w1/d")
RCK, RCD = ROOT / "data/regen/harj_struct/R/rck.parquet", ROOT / "data/regen/harj_struct/RD/rcd.parquet"
ROWS = {"W1-D1": ("main", "CK"), "W1-D1a": ("abl", "CK"), "W1-D1p": ("ctrl", "CK"), "W1-D1d": ("main", "CD")}
NEST = {"nest_ck": ("nest", "CK"), "nest_cd": ("nest", "CD")}
SPEC = {"CK": ("CK", "R", "blocks"), "CD": ("CD", "R")}
CODE = ("wd_feat", "wd_walk", "cm_feat", "cm_model", "cm_layers", "r_loss", "r_walk", "r_walk_ctx", "rd_walk", "rd_model")
_B: dict = {}


def base() -> dict:
    """Окно M (d, t_plus, rv, C, π, M, …), gap и входы wd_feat — один раз на процесс."""
    if not _B:
        x, gap = L.inputs()
        _B.update(x=x, gap=gap, inp=WF.load_inputs())
    return _B


def ctx_of(kind: str, x: pd.DataFrame | None = None) -> Ctx:
    b = base()
    x = b["x"] if x is None else x
    D = CM.build_data(x, WF.features(kind, b["inp"]))
    return Ctx("CK", D, RL.level_arrays("CK", D, x), x, b["gap"])


def _spec(row: str) -> tuple:
    return (ROWS.get(row) or NEST[row])


def walk(row: str, ctx: Ctx | None = None, positions=None, work=None) -> list:
    kind, form = _spec(row)
    ctx = ctx_of(kind) if ctx is None else ctx
    if form == "CD":
        return RDW.walk("rcd", ctx, positions, work, spec=SPEC["CD"])
    return W.walk_variant(row, ctx, positions, work, spec=SPEC["CK"])


def assemble(row: str, ctx: Ctx, parts: list) -> pd.DataFrame:
    if _spec(row)[1] == "CD":
        return RDW.assemble("rcd", ctx, parts, spec=SPEC["CD"])
    return W.assemble("rck", ctx, parts)


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_key() -> str:
    h = hashlib.sha256()
    for n in CODE:
        h.update((Path(__file__).parent / (n + ".py")).read_bytes())
    for p in (CF.FEAT_PATH, CF.C_PARQ, RR.PATH):
        h.update(_sha(p).encode())
    return h.hexdigest()[:12]


def check_frame(df: pd.DataFrame) -> list:
    r = pd.read_parquet(RCK, columns=["d", "t_plus", "rv"])
    bad = [] if len(df) == len(r) and all((df[k].to_numpy() == r[k].to_numpy()).all() for k in ("d", "t_plus", "rv")) else ["d, t_plus, rv ≠ rck побитно"]
    F = df["F"].to_numpy(float)
    return bad + ([] if np.isfinite(F).all() and (F > 0).all() else ["F нефинитен или ≤ 0"])


def run(row: str) -> pd.DataFrame:
    from models_v2.s18 import w1_reg as REG
    if row not in ROWS:
        raise SystemExit("ряд %s не из манифеста D" % row)
    REG.require("D", row)
    p = OUT_DIR / (row + ".parquet")
    if p.exists():
        raise SystemExit("%s уже есть — перезапись отказана" % p)
    ctx = ctx_of(_spec(row)[0])
    df = assemble(row, ctx, walk(row, ctx, work=SP / "_part" / ("%s_%s" % (row, code_key()))))
    bad = check_frame(df)
    if bad:
        raise SystemExit("%s: %s — запись отказана" % (row, "; ".join(bad)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / (row + ".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(p)
    return df


if __name__ == "__main__":
    if "--run" not in sys.argv:
        raise SystemExit("укажите --run W1-D1|W1-D1a|W1-D1p|W1-D1d")
    r, t0 = sys.argv[sys.argv.index("--run") + 1], time.time()
    print("%s: записано %d строк, %.0f с" % (r, len(run(r)), time.time() - t0))
