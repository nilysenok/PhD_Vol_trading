"""W2-G: помесячный проход клеток и переобученных контролей под процедурой R, слои X1 и W5-G над C (карточка `docs/otchety/harj_struct/W2/G/CARD.md`, разд. «Обучение», «Ряды»).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Проход — `wa_walk.walk` / `assemble` W1-A импортом без правок (протокол S-RCK: переоценка в первый торговый день месяца D, пул t⁺ ≤ D, |P| ≥ 630, Λ, 3 блока × 126, «2 из 3»);
признак месяца D — от θ^{год D} (№ 146); маска `ok` = маска W1-A (`wa_walk.feats`) ∧ конечность всех видов склада G.
W2-G1 = W1-A1 — копия байтов `data/regen/harj_struct/W1/A/W1-A1.parquet` (sha сверяется), без пересчёта (Ж-276). `repro()` — технический гейт: клетка 11 тем же проходом в scratchpad = W1-A1 (F, C) побитно; ничего не пишет вне scratchpad.
API: `KINDS` (id → вид склада G), `W1A1`, `W1A1_SHA`, `OUT_DIR`, `PART`; `feats(w1st, gst, x) -> {Y: {виды W1-A, виды G, ok}}`; `series(ctx, F, kind, ref, work=None) -> DataFrame`; `run(id)`; `repro()`.
Запуск (после «зарегистрировано»): python3 -W ignore -m models_v2.s18.wg_walk --run W2-G1|W2-G1a|…|W2-G1f | --run-all | --repro"""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import r_walk_ctx as RC
from models_v2.s18 import wa_data as WD
from models_v2.s18 import wa_walk as WW
from models_v2.s18 import wg_data as GD

torch.set_num_threads(1)
KINDS = {"W2-G1a": "c00", "W2-G1b": "c10", "W2-G1c": "c01", "W2-G1d": "r01", "W2-G1e": "r10", "W2-G1f": "r00"}
IDS = ("W2-G1",) + tuple(KINDS)
W1A1 = WD.ROOT / "data/regen/harj_struct/W1/A/W1-A1.parquet"
W1A1_SHA = "6dc5a72b6c9ac0bd64b507dcdfdd1e1f51100ba8c383139ace6bf8e6b5a82c65"
OUT_DIR = WD.ROOT / "data/regen/harj_struct/W2/G"
PART = OUT_DIR / "_part"
SCR_PART = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w2/g/repro_part")


def feats(w1st: pd.DataFrame, gst: pd.DataFrame, x: pd.DataFrame, kinds=GD.KINDS) -> dict:
    F = WW.feats(w1st, x)
    pos = pd.DatetimeIndex(gst["date"]).get_indexer(pd.DatetimeIndex(x["d"]))
    if (pos < 0).any():
        raise SystemExit("wg_walk: день d пары вне склада G")
    for Y in WD.YEARS:
        for k in kinds:
            F[Y][k] = GD.y_of(gst, k, Y)[pos]
        F[Y]["ok"] = F[Y]["ok"] & np.all([np.isfinite(F[Y][k]) for k in kinds], axis=0)
    return F


def code_key() -> str:
    h = hashlib.sha256()
    for n in ("r_loss", "r_walk", "wa_filt", "wa_data", "wa_model", "wa_walk", "wg_filt", "wg_data", "wg_walk"):
        h.update((Path(__file__).parent / (n + ".py")).read_bytes())
    return h.hexdigest()[:12]


def series(ctx, F: dict, kind: str, ref, work=None) -> pd.DataFrame:
    return WW.assemble(ctx, WW.walk(ctx, F, kind, ref, work=work, quiet=True))


def _put(df: pd.DataFrame, name: str) -> Path:
    p = OUT_DIR / (name + ".parquet")
    if p.exists():
        raise SystemExit("%s существует — перезапись отказана" % p)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / (name + ".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(p)
    return p


def _copy_w1a1() -> Path:
    raw = W1A1.read_bytes()
    if hashlib.sha256(raw).hexdigest() != W1A1_SHA:
        raise SystemExit("W1-A1.parquet: sha256 ≠ %s — копия отказана" % W1A1_SHA[:12])
    p = OUT_DIR / "W2-G1.parquet"
    if p.exists():
        raise SystemExit("%s существует — перезапись отказана" % p)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / "W2-G1.parquet.tmp"
    tmp.write_bytes(raw)
    tmp.replace(p)
    return p


def _inputs() -> tuple:
    w1st, _ = WD.load(WD.OUT)
    gst, _ = GD.load(GD.OUT)
    ctx = RC.make_ctx("CK")
    ref = pd.read_parquet(WW.RCK)["C"].to_numpy(float)
    return ctx, feats(w1st, gst, ctx.x), ref


def run(rid: str, cache: dict | None = None) -> Path:
    from models_v2.s18 import w1_reg
    w1_reg.require("G", rid)
    if rid == "W2-G1":
        return _copy_w1a1()
    if rid not in KINDS:
        raise SystemExit("--run: id ∈ %s" % list(IDS))
    ctx, F, ref = cache["inp"] if cache and "inp" in cache else _inputs()
    if cache is not None:
        cache["inp"] = (ctx, F, ref)
    return _put(series(ctx, F, KINDS[rid], ref, work=PART / ("%s_%s" % (rid, code_key()))), rid)


def repro() -> bool:
    from models_v2.s18 import w1_reg
    w1_reg.require("G", "W2-G1")
    ctx, F, ref = _inputs()
    df = series(ctx, F, "c11", ref, work=SCR_PART / code_key())
    w = pd.read_parquet(W1A1)
    same = {k: bool(np.array_equal(df[k].to_numpy(), w[k].to_numpy())) for k in ("d", "t_plus", "rv", "C", "F")}
    ok = all(same.values())
    print("repro: клетка 11 проходом G = W1-A1 побитно %s (%s); max |ln F − ln F_W1| %.2e" % (ok, same, float(np.max(np.abs(np.log(df["F"].to_numpy(float)) - np.log(w["F"].to_numpy(float)))))))
    return ok


if __name__ == "__main__":
    t0 = time.time()
    if "--run" in sys.argv:
        v = sys.argv[sys.argv.index("--run") + 1]
        print("%s: записано %s, %.0f с" % (v, run(v), time.time() - t0))
    elif "--run-all" in sys.argv:
        c: dict = {}
        for v in IDS:
            print("%s: записано %s, %.0f с" % (v, run(v, c), time.time() - t0), flush=True)
    elif "--repro" in sys.argv:
        sys.exit(0 if repro() else 1)
    else:
        raise SystemExit("укажите --run <id>, --run-all или --repro; проверки — models_v2.s18.wg_chk --all")
