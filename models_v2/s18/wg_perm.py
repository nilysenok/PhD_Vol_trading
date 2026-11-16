"""W2-G: распределение перестановок (карточка `docs/otchety/harj_struct/W2/G/CARD.md`, разд. «Перестановки»; план W2 разд. 4 — справочно, ряды-перестановки не испытания).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Набор (а) — фиксированные θ^Y_dyn, клетки c01 и c00, j = 0…199 (одна π^j в обеих клетках); набор (б) — сопоставимое переобучение, клетки r01 и r00, j = 0…49 (θ^Y переобучается на каждой π^j).
Для каждого j: признаки — `wg_data.cells(prep, θ_dyn, j, виды)`, проход — `wg_walk.series` (тот же, что у зарегистрированных рядов, без кэша частей). j = 0 обязан совпасть с зарегистрированным рядом (W2-G1c/a/d/f) побитно — проверка в `wg_dec`.
Выход: `data/regen/harj_struct/W2/G/perm/<вид>_j<NNN>.parquet` (d, t_plus, rv, C, F, lam, active; метаданные `v` = "wg-perm-1", `j`, `theta`); существующий файл не перезаписывается (повторный запуск продолжает с места).
Запуск (после «зарегистрировано», через `w1_queue`): python3 -W ignore -m models_v2.s18.wg_perm --set a|b --from J0 --to J1"""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import json
import sys
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import r_walk_ctx as RC
from models_v2.s18 import wa_data as WD
from models_v2.s18 import wa_walk as WW
from models_v2.s18 import wg_data as GD
from models_v2.s18 import wg_walk as GW

torch.set_num_threads(1)
VERSION = "wg-perm-1"
SETS = {"a": (("c01", "c00"), 200), "b": (("r01", "r00"), 50)}
PERM_DIR = WD.ROOT / "data/regen/harj_struct/W2/G/perm"
COLS = ("d", "t_plus", "rv", "C", "F", "lam", "active")


def path_of(kind: str, j: int):
    return PERM_DIR / ("%s_j%03d.parquet" % (kind, j))


def _put(df, kind: str, j: int, theta: dict) -> None:
    p = path_of(kind, j)
    if p.exists():
        raise SystemExit("%s существует — перезапись отказана" % p)
    PERM_DIR.mkdir(parents=True, exist_ok=True)
    tab = pa.Table.from_pandas(df[list(COLS)], preserve_index=False)
    md = {"v": VERSION, "j": str(j), "kind": kind, "theta": json.dumps(theta), "code_key": GW.code_key()}
    tab = tab.replace_schema_metadata({**(tab.schema.metadata or {}), **{k.encode(): v.encode() for k, v in md.items()}})
    tmp = PERM_DIR / ("%s_j%03d.parquet.tmp" % (kind, j))
    pq.write_table(tab, tmp)
    tmp.replace(p)


def run(s: str, j0: int, j1: int) -> int:
    from models_v2.s18 import w1_reg
    w1_reg.require("G", "W2-G1a")
    kinds, P = SETS[s]
    if not 0 <= j0 < j1 <= P:
        raise SystemExit("--from/--to вне 0…%d" % P)
    src = Src()
    prep = WD.prepare(src.bars("SBER", LAST_SESSION), src.index_days(LAST_SESSION))
    th, _ = GD.theta_w1()
    w1st, _ = WD.load(WD.OUT)
    ctx = RC.make_ctx("CK")
    ref = pd.read_parquet(WW.RCK)["C"].to_numpy(float)
    n = 0
    for j in range(j0, j1):
        todo = [k for k in kinds if not path_of(k, j).exists()]
        if not todo:
            continue
        t0 = time.time()
        gst, meta = GD.cells(prep, th, j, kinds=todo)
        F = GW.feats(w1st, gst, ctx.x, kinds=todo)
        for k in todo:
            _put(GW.series(ctx, F, k, ref), k, j, {Y: v.get(k, v["dyn"]) for Y, v in meta["theta"].items()})
            n += 1
        print("набор %s j %d: %s, %.0f с" % (s, j, todo, time.time() - t0), flush=True)
    return n


if __name__ == "__main__":
    a = sys.argv
    if "--set" not in a or "--from" not in a or "--to" not in a:
        raise SystemExit("укажите --set a|b --from J0 --to J1")
    s = a[a.index("--set") + 1]
    if s not in SETS:
        raise SystemExit("--set ∈ a, b")
    print("записано рядов: %d" % run(s, int(a[a.index("--from") + 1]), int(a[a.index("--to") + 1])))
