"""G2: 3 зерна × 9 шагов × (цепочка + TR) = 81 обучение, возобновление по файлам шагов в scratch. Один процесс, потоки ≤ 3.
Аргумент: tag (по умолчанию 'honest'), mode признаков (honest|incl_d|plus1), seeds через запятую, TR-мутант (trmut=1)."""
import sys
sys.path.insert(0, "docs/plany/lgbm/proverka/H1F")
import pickle
import time

import numpy as np
import pandas as pd

import pc

tag = sys.argv[1] if len(sys.argv) > 1 else "honest"
mode = sys.argv[2] if len(sys.argv) > 2 else "honest"
assert mode in ("honest", "incl_d", "plus1"), f"режим признаков {mode!r}"
seeds = tuple(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else pc.SEEDS
done = lambda s, Y: pc.step_paths(tag, s, Y).exists()
todo = [(s, Y) for s in seeds for Y in pc.YEARS if not done(s, Y)]
print(f"{tag}: осталось шагов {len(todo)} из {len(seeds) * len(pc.YEARS)}", flush=True)
if todo:
    inp, calls = pc.inputs()
    print("чтения входов с предикатом:", calls, flush=True)
    pr, X = inp[0], inp[1]
    F = pc.vol_feats(pc.read_panel(), mode) if mode != "honest" else pd.read_parquet(pc.SCR / "mine_vol_full.parquet")
    X2 = np.hstack([X, pc.attach(pr, F)])
    sp = pc.spec_full()
    t0 = time.time()
    for s, Y in todo:
        t1 = time.time()
        r = pc.run_step(inp, X2, sp, s, Y)
        pickle.dump(r, open(pc.step_paths(tag, s, Y), "wb"))
        print(f"seed {s} шаг {Y}: деревьев цепочка {r['chain']['meta']['n_trees']} TR {r['tr']['meta']['n_trees']}, {time.time() - t1:.1f} с", flush=True)
        if time.time() - t0 > 480:
            print("лимит 8 минут: прерываю, повторить команду", flush=True)
            break
n = sum(done(s, Y) for s in seeds for Y in pc.YEARS)
print(f"done {n * 3} обучений из {len(seeds) * len(pc.YEARS) * 3}")
sys.exit(0 if n == len(seeds) * len(pc.YEARS) else 2)
