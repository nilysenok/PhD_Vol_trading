"""VERIFY_S7B (G4, G7): XGBoost h1 — мои переобучения. Запуск: python3 -W ignore vx1.py <случай> <зерно> [n_jobs] [мутант]
Случаи: G120 (база решений, глубина 8, 120 деревьев), D4 (глубина 4), S1 (= D4 с зерном 42, проверка вложения). Выход: mine_x1_<случай>_s<зерно>[_<мутант>].parquet, .json (журнал моделей).
Допуск объявлен заранее: побитно (float32 XGBoost, порядок строк как у Ctx, XGBoost 2.1.x)."""
import json
import sys
import time

import xgboost as xgb

from vxlib import *  # noqa: F401,F403

case, seed = sys.argv[1], int(sys.argv[2])
nj = int(sys.argv[3]) if len(sys.argv) > 3 else 2
mut = sys.argv[4] if len(sys.argv) > 4 else None
DEPTH = {"G120": 8, "D4": 4, "S1": 4}[case]
t0 = time.time()
cx = make_ctx(1)
par = hp(1, DEPTH, "json")
meta = json.loads((RG / "T2/T2S5.S1_h1_dev_s42.json").read_text())
feats = meta["features"]
COLS = [c for c in cx.cols if c in set(feats)]  # 234 входа «ALL»: матрица Ctx содержит ещё rv_w0, rv_m0 (в ALL не входят — по карточке: 23 + 99 + 80 + 32)
assert len(feats) == 234 and len(COLS) == 234 and COLS == feats, "состав 234 входов"
print(f"XGBoost {xgb.__version__}; матрица {cx.X.shape}; hp из json диссертации: {par}; hp автора (мета S1): {meta['hp']}")
assert {k: v for k, v in meta["hp"].items() if k != "n_jobs"} == par or case == "G120", "hp не совпали с метой автора"
df, log = run(cx, COLS, par, cap=764, fixed=120, refit=1, seed=seed, nj=nj, mut=mut)
tag = f"mine_x1_{case}_s{seed}" + (f"_{mut}" if mut else "") + (f"_nj{nj}" if nj != 2 else "")
df.to_parquet(HERE / f"{tag}.parquet")
log.to_json(HERE / f"{tag}.json", orient="records")
print(log.to_string())
print(case, "seed", seed, "n_jobs", nj, "мутант", mut, "строк", len(df), f"{time.time() - t0:.0f} с")
