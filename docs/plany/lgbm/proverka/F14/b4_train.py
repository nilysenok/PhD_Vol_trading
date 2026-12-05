"""G9/G12: обучение H1-5.OBA своим драйвером: зерно × шаги 2017–2025 × (цепочка + TR). Возобновление по файлам шагов в scratch.
Аргументы: tag, mode (honest | next), зёрна через запятую, [годы через запятую]. mode next — МУТАНТ: lx, lx5 дня d берутся у следующей сессии (бар d+1).
Лимит одной команды — 8 минут: после лимита выход с кодом 2, повторить (возобновление). Потоки LightGBM — THREADS (по умолчанию 3)."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/F14")
import os
import pickle
import time

import numpy as np
import pandas as pd

import pc14 as pc

tag = sys.argv[1]
mode = sys.argv[2]
assert mode in ("honest", "next"), mode
seeds = tuple(int(x) for x in sys.argv[3].split(","))
years = tuple(int(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else pc.YEARS
threads = int(os.environ.get("THREADS", pc.THREADS))
NAMES = ("vol20", "vol60", "lx", "lx5")
done = lambda s, Y: pc.step_paths(tag, s, Y).exists()
todo = [(s, Y) for s in seeds for Y in years if not done(s, Y)]
print(f"{tag}: осталось шагов {len(todo)} из {len(seeds) * len(years)}, потоков {threads}", flush=True)
if todo:
    inp, calls = pc.inputs()
    print("чтения входов с предикатом:", calls, flush=True)
    pr, X = inp[0], inp[1]
    if mode == "honest":
        F = pd.read_parquet(pc.SCR / "mine_oba_full.parquet")
    else:
        import bars14 as B
        F0 = pd.read_parquet(pc.SCR / "mine_oba_full.parquet")
        days = {t: pd.read_parquet(pc.SCR / f"days_{t}.parquet") for t in B.TICKERS}
        N = pd.concat([B.feats_of(days[t], "next").assign(ticker=t) for t in B.TICKERS], ignore_index=True)
        F = F0.drop(columns=["lx", "lx5"]).merge(N, on=["date", "ticker"], how="left", validate="one_to_one")
    X2 = np.hstack([X, pc.attach(pr, F, NAMES)])
    print("матрица", X2.shape, "NaN в 4 новых столбцах", int(np.isnan(X2[:, -4:]).sum()), flush=True)
    sp = pc.spec_full()
    t0 = time.time()
    for s, Y in todo:
        t1 = time.time()
        r = pc.run_step(inp, X2, sp, s, Y, threads)
        pickle.dump(r, open(pc.step_paths(tag, s, Y), "wb"))
        print(f"seed {s} шаг {Y}: деревьев цепочка {r['chain']['meta']['n_trees']} TR {r['tr']['meta']['n_trees']}, {time.time() - t1:.1f} с", flush=True)
        if time.time() - t0 > float(os.environ.get("LIMIT", 480)):  # в фоне LIMIT большой; на переднем плане — 8 минут
            print("лимит времени: прерываю, повторить команду", flush=True)
            break
n = sum(done(s, Y) for s in seeds for Y in years)
print(f"done {n * 3} обучений из {len(seeds) * len(years) * 3}")
sys.exit(0 if n == len(seeds) * len(years) else 2)
