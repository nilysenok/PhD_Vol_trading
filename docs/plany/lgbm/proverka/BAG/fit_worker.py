"""Воркер обучений проверяющего: процесс k из n берёт задания с номером ≡ k (mod n) из `bag_lib.jobs()`; готовые (npy + json) пропускает; запись атомарна.
Запуск: python3 -W ignore fit_worker.py K N [бюджет_секунд]  (n_jobs = 1 у каждой модели; потоков всего = N)."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bag_lib as L  # noqa: E402


def main(k: int, n: int, budget: float) -> None:
    t0 = time.time()
    L.OUT.mkdir(parents=True, exist_ok=True)
    pr, X, ylog, cols = L.build_matrix()
    mine = [j for i, j in enumerate(L.jobs()) if i % n == k]
    done = 0
    for tag, member, Y, seed, b, frac, mut in mine:
        a, j = L.path_of(tag, member, Y, seed, b), L.path_of(tag, member, Y, seed, b, "json")
        if a.exists() and j.exists():
            done += 1
            continue
        if time.time() - t0 > budget:
            continue
        r = L.fit_one(pr, X, ylog, cols, member, Y, seed, b, frac, mut)
        tmp = a.with_name(a.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.save(fh, r["raw"])
        os.replace(tmp, a)
        j.write_text(json.dumps({**r["meta"], "tag": tag}))
        done += 1
        print(f"{tag} {member} y{Y} s{seed} b{b:02d} деревьев {r['meta']['n_trees']} строк {r['meta']['n_use']} за {r['meta']['wall_s']} с", flush=True)
    print(f"воркер {k}/{n}: готово {done} из {len(mine)}, {time.time() - t0:.0f} с", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 1e9)
