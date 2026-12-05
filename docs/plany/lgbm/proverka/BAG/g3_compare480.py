"""G3: мои 480 обучений (2 члена × 5 шагов × 3 зерна × 16) против сырых рядов автора `data/regen/gl3v_lgbm/h22bag/*.npy` (по одному ключу на файл) и его мета (json): деревья, строки, выброшенные строки."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bag_lib as L  # noqa: E402


def main() -> int:
    n_ok, n_have, worst, bad, rows = 0, 0, 0.0, [], []
    for m in L.MEMBERS:
        for Y in L.YEARS:
            for s in L.SEEDS:
                for b in range(1, L.B + 1):
                    a = L.path_of("main", m, Y, s, b)
                    ga = glob.glob(str(L.AUT / f"{m}.y{Y}.s{s}.b{b:02d}.*.npy"))
                    gj = glob.glob(str(L.AUT / f"{m}.y{Y}.s{s}.b{b:02d}.*.json"))
                    if len(ga) != 1 or len(gj) != 1:
                        bad.append((m, Y, s, b, "файлов автора не один", len(ga), len(gj)))
                        continue
                    if not (a.exists() and L.path_of("main", m, Y, s, b, "json").exists()):
                        continue
                    n_have += 1
                    mine, theirs = np.load(a), np.load(ga[0])
                    mj, tj = json.loads(L.path_of("main", m, Y, s, b, "json").read_text()), json.loads(open(gj[0]).read())
                    d = float(np.abs(mine - theirs).max()) if mine.shape == theirs.shape else float("inf")
                    meta_ok = (mj["n_trees"], mj["n_use"], mj["n_drop"]) == (tj["n_trees"], tj["n_use"], tj["n_drop"])
                    worst = max(worst, d)
                    if d <= 1e-9 and meta_ok:
                        n_ok += 1
                    else:
                        bad.append((m, Y, s, b, d, meta_ok))
                    rows.append((m, Y, s, b, d, meta_ok, mj["n_trees"], mj["n_use"], mj["n_drop"], int((mine != theirs).sum())))
    import pandas as pd
    pd.DataFrame(rows, columns=["member", "year", "seed", "b", "max_abs_dRaw", "meta_ok", "n_trees", "n_use", "n_drop", "n_unequal_cells"]).to_csv(L.REPO / "docs/plany/lgbm/proverka/BAG/PROV_480_sverka.csv", index=False)
    print(f"готово моих моделей {n_have} из 480; совпало (|Δ raw| ≤ 1e-9 и мета) {n_ok}; max |Δ raw| = {worst:.3e}; побитно равных: {sum(1 for r in rows if r[-1] == 0)}; расхождений {len(bad)}")
    for r in bad[:10]:
        print("  ", r)
    ok = n_have == 480 and n_ok == 480
    print("G3:", "OK" if ok else "НЕ ЗАКРЫТ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
