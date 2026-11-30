"""VERIFY_S7B (G5, G7): XGBoost h5 — мои переобучения. Запуск: python3 -W ignore vx2.py <случай> <зерно> [n_jobs] [мутант]
Случаи: D1 (база решений: 8 входов, пни, ES-потолок 1000), K2 (F7: 7 входов без jump_annualized, потолок ES 200), T200, F7.
Выход: mine_x2_<случай>_s<зерно>[_<мутант>][_nj].parquet/.json. Допуск объявлен заранее: побитно."""
import sys
import time

from vxlib import *  # noqa: F401,F403

case, seed = sys.argv[1], int(sys.argv[2])
nj = int(sys.argv[3]) if len(sys.argv) > 3 else 2
mut = sys.argv[4] if len(sys.argv) > 4 else None
SPEC = {"D1": ("F8", 1000), "K2": ("F7", 200), "T200": ("F8", 200), "T300": ("F8", 300), "F7": ("F7", 1000)}[case]
cols = SMALL[SPEC[0]]
t0 = time.time()
cx = make_ctx(5)
par = hp(5, 1, "h0")
print(f"XGBoost {xgb.__version__}; матрица {cx.X.shape}; входы {cols}; hp {par}; потолок ES {SPEC[1]}")
df, log = run(cx, cols, par, cap=SPEC[1], fixed=None, refit=1, seed=seed, nj=nj, mut=mut)
tag = f"mine_x2_{case}_s{seed}" + (f"_{mut}" if mut else "") + (f"_nj{nj}" if nj != 2 else "")
df.to_parquet(HERE / f"{tag}.parquet")
log.to_json(HERE / f"{tag}.json", orient="records")
print(log.to_string())
print(case, "seed", seed, "n_jobs", nj, "мутант", mut, "строк", len(df), f"{time.time() - t0:.0f} с")
