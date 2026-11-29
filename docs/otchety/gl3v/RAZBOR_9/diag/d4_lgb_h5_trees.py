"""RAZBOR_9 diag d4: LightGBM h5 `T3S2.R2` — число деревьев ранней остановки по моделям dev (из меты рядов).

Нужно для карточки LIST_L5: фиксированное число деревьев без ранней остановки объявляется до счёта
по мете базы (как G100 у XGBoost h5 в `T2/S2/S2_CARD.md` разд. 2). Потерь здесь нет.
Запуск: python3 docs/otchety/gl3v/RAZBOR_9/diag/d4_lgb_h5_trees.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from common_diag import REGEN, save


def main() -> int:
    rows = []
    for seed in (42, 43, 44):
        meta = json.loads((REGEN / f"T3/T3S2.R2.h5.s{seed}.json").read_text())
        seen = set()
        for st in meta["steps"]:
            if st["model_year"] in seen:
                continue
            seen.add(st["model_year"])
            rows.append({"seed": seed, "model_year": st["model_year"], "n_fit": st["n_fit"], "n_trees": st["n_trees"]})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    print(f"моделей {len(t)}; деревьев: min {t.n_trees.min()}, медиана {np.median(t.n_trees):.0f}, "
          f"среднее {t.n_trees.mean():.1f}, max {t.n_trees.max()}")
    save(t, "d4_lgb_h5_r2_trees.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
