"""W3 команда L (`docs/otchety/harj_struct/W3/L/CARD.md` разд. 3–4): проход рядов W3-L1 (апостериор длины режима), W3-L1a (постоянная память P̄), W3-L1b (MAP), W3-L1c (апостериор s − 252)
под процедурой R в форме C-K. Меняется только память члена шока: колонки c_m, p_m копии `CM/feat.parquet` := exp(μ̂) режима (`wl_bocpd`), поэтому z_X = x_d − μ̂_X,d в `cm_model.build_data`.
Только импорт `r_walk`, `r_walk_ctx`, `r_loss`, `cm_model`, `cm_layers`, `cm_feat`, `w1_reg` (без правок). Цель Data.rv = x.rv (обычная RV, побитно rck.rv); слои X1, W5 — `r_walk.assemble`.
API: `ROWS` (id → режим памяти), `NEST` (`nest` — память X_m без изменений ⇒ S-RCK побитно); `base()`; `memory()` (кэш `wl_bocpd.series` по c и p); `features(mode)`;
`ctx_of(mode, x=None)` (x — подмена окна M, только для синтетических проверок); `walk(row, ctx=None, positions=None, work=None)`; `assemble(ctx, parts, mode)`; `code_key()`; `guard(row)`; `run(row)`.
Запуск: python3 -W ignore -m models_v2.s18.wl_walk --run W3-L1|W3-L1a|W3-L1b|W3-L1c (после регистрации, через `w1_queue`); проверки — `wl_chk.py`."""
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
from models_v2.s18 import wl_bocpd as B
from models_v2.s18.r_walk_ctx import Ctx

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data/regen/harj_struct/W3/L"
SP = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w3/l")
RCK = ROOT / "data/regen/harj_struct/R/rck.parquet"
ROWS = {"W3-L1": "post", "W3-L1a": "const", "W3-L1b": "map", "W3-L1c": "shift"}
NEST = {"nest": "orig"}
SPEC = ("CK", "R", "blocks")
CODE = ("wl_bocpd", "wl_walk", "cm_feat", "cm_model", "cm_layers", "r_loss", "r_walk", "r_walk_ctx")
_B: dict = {}


def base() -> dict:
    """Окно M, gap и склад признаков C — один раз на процесс."""
    if not _B:
        x, gap = L.inputs()
        _B.update(x=x, gap=gap, feat=CF.load_feat())
    return _B


def memory(feat: pd.DataFrame | None = None) -> dict:
    """{'c': series, 'p': series} — `wl_bocpd.series` по ln c, ln p сессий склада (кэш для боевого склада)."""
    own = feat is None
    if own and "mem" in _B:
        return _B["mem"]
    feat = base()["feat"] if own else feat
    seg, dates = feat["seg"].to_numpy(), feat.index
    with np.errstate(divide="ignore", invalid="ignore"):
        mem = {k: B.series(np.log(feat[k].to_numpy(float)), seg, dates) for k in ("c", "p")}
    if own:
        _B["mem"] = mem
    return mem


def features(mode: str, feat: pd.DataFrame | None = None, mem: dict | None = None) -> pd.DataFrame:
    """Копия склада; mode = orig — без изменений; иначе c_m, p_m := exp(μ̂) режима mode (остальные колонки побитно прежние)."""
    f0 = base()["feat"] if feat is None else feat
    out = f0.copy()
    if mode == "orig":
        return out
    mem = memory(None if feat is None else feat) if mem is None else mem
    for k in ("c", "p"):
        out[k + "_m"] = np.exp(mem[k]["mu_" + mode])
    return out


def ctx_of(mode: str, x: pd.DataFrame | None = None) -> Ctx:
    b = base()
    x = b["x"] if x is None else x
    D = CM.build_data(x, features(mode))
    return Ctx("CK", D, RL.level_arrays("CK", D, x), x, b["gap"])


def _mode(row: str) -> str:
    return ROWS.get(row) or NEST[row]


def walk(row: str, ctx: Ctx | None = None, positions=None, work=None) -> list:
    ctx = ctx_of(_mode(row)) if ctx is None else ctx
    return W.walk_variant(row, ctx, positions, work, spec=SPEC)


def assemble(ctx: Ctx, parts: list, mode: str = "orig") -> pd.DataFrame:
    df = W.assemble("rck", ctx, parts)
    if mode == "orig":
        return df
    mem, feat = memory(), base()["feat"]
    i = feat.index.get_indexer(pd.DatetimeIndex(df["d"]))
    for k in ("c", "p"):
        s = mem[k]
        df["z_" + k] = np.log(feat[k].to_numpy(float))[i] - s["mu_" + mode][i]
        df["k_" + k], df["er_" + k] = s["k_" + mode][i], s["er_" + mode][i]
    return df


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_key() -> str:
    h = hashlib.sha256()
    for n in CODE:
        h.update((Path(__file__).parent / (n + ".py")).read_bytes())
    for p in (CF.FEAT_PATH, CF.C_PARQ, RCK):
        h.update(_sha(p).encode())
    return h.hexdigest()[:12]


def check_frame(df: pd.DataFrame) -> list:
    r = pd.read_parquet(RCK, columns=["d", "t_plus", "rv"])
    bad = [] if len(df) == len(r) and all((df[k].to_numpy() == r[k].to_numpy()).all() for k in ("d", "t_plus", "rv")) else ["d, t_plus, rv ≠ rck побитно"]
    F = df["F"].to_numpy(float)
    return bad + ([] if np.isfinite(F).all() and (F > 0).all() else ["F нефинитен или ≤ 0"])


def guard(row: str) -> Path:
    """Отказ ДО счёта и записи: ряд не из манифеста, нет строки реестра (реестр до прогона), выход уже есть (без перезаписи)."""
    from models_v2.s18 import w1_reg as REG
    if row not in ROWS:
        raise SystemExit("ряд %s не из манифеста L" % row)
    REG.use_wave("W3")
    REG.require("L", row)
    p = OUT_DIR / (row + ".parquet")
    if p.exists():
        raise SystemExit("%s уже есть — перезапись отказана" % p)
    return p


def run(row: str) -> pd.DataFrame:
    p = guard(row)
    mode = _mode(row)
    ctx = ctx_of(mode)
    df = assemble(ctx, walk(row, ctx, work=SP / "_part" / ("%s_%s" % (row, code_key()))), mode)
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
        raise SystemExit("укажите --run W3-L1|W3-L1a|W3-L1b|W3-L1c")
    r, t0 = sys.argv[sys.argv.index("--run") + 1], time.time()
    print("%s: записано %d строк, %.0f с" % (r, len(run(r)), time.time() - t0))
