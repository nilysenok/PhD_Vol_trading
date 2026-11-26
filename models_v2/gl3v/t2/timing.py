"""D-12: замер времени 10 обучений (шаг Y=2021, nthread=1) и пересчёт бюджета. CLI: --h {1,5,22}.

Обучения: 5 с json-потолком деревьев и 5 с потолком 1000 (X3c), seeds 42…46; ES patience 50 на году Y-1.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t2 import core

CARD_SEC = 10.0  # допущение карточки (разд. 3.3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, required=True)
    h = ap.parse_args().h
    pr = core.load_x0(h)
    cols = data.feature_names("diss")
    st = wf.split(pr, 2021, mode="diss")
    X, Xv = core.clean(pr.loc[st.train, cols].to_numpy()), core.clean(pr.loc[st.val, cols].to_numpy())
    y, yv = np.log(pr.loc[st.train, "y"].to_numpy() + 1e-10), np.log(pr.loc[st.val, "y"].to_numpy() + 1e-10)
    res = {"json": [], "cap1000": []}
    for cap_name, cap in (("json", None), ("cap1000", 1000)):
        for seed in range(42, 47):
            t0 = time.time()
            m = core.fit(core.json_params(h, seed, cap), X, y, Xv, yv)
            res[cap_name].append((time.time() - t0, int(m.best_iteration) + 1))
    for k, v in res.items():
        s = [a for a, _ in v]
        print(f"h={h} {k}: mean_sec={np.mean(s):.1f} max_sec={max(s):.1f} trees={[b for _, b in v]}")
    allsec = [a for v in res.values() for a, _ in v]
    mean = float(np.mean(allsec))
    print(f"h={h} 10 trainings mean_sec={mean:.1f} ratio_to_card={mean / CARD_SEC:.2f} "
          f"{'STOP (>2x)' if mean > 2 * CARD_SEC else 'ok (<=2x)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
