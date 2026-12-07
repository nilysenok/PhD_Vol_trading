"""К11-П п. 3: метрики версии своим кодом (k11_metriki) против krug_11/VYBOR_K11.csv, 6 знаков.
Запуск из корня копии: OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/k11/k11_p3_metriki.py"""
import csv
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/k11")
import k11_metriki as M  # noqa: E402

VYBOR = "docs/plany/xgb/tik/krug_11/VYBOR_K11.csv"
EXPECT_NEW = {1: 17, 5: 85, 22: 374}

if __name__ == "__main__":
    rows = list(csv.DictReader(open(VYBOR), delimiter=";"))
    bad = 0
    for r in rows:
        h, st, form = int(r["h"]), r["stupen"], r["forma"]
        df = M.fill_targets(M.read_cells(st, h), h)
        n_filled = int(df["filled"].sum())
        f = M.forms(df, st, h)[form]
        got = M.four(df, f)
        want = {"full_A": r["M17_full_A"], "full_B": r["M17_full_B"], "t2019": r["M17_2019"], "dev": r["M17_dev"]}
        line = []
        for k, v in want.items():
            w = float(v.replace(",", "."))
            ok = round(got[k], 6) == round(w, 6)
            bad += not ok
            line.append(f"{k}: свой {got[k]:.6f} / файл {w:.6f} {'ok' if ok else 'РАСХОЖДЕНИЕ'}")
        print(f"h{h} {st} {form}: заполнено целей из панели {n_filled} (ожид. {EXPECT_NEW[h]}); n_A {int((df['rv'] > 0).sum())}; " + "; ".join(line))
        bad += n_filled != EXPECT_NEW[h]
    print("расхождений:", bad)
