"""G1: моя сборка матрицы / P-деления / параметров = проект (сравнение: `lgbm_h22n.panel.build_matrix`, `t3.eng.make_split`, `t3.eng._params`, `t3c7.fit.mono_vector` — только для сверки)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bag_lib as L  # noqa: E402

sys.path.insert(0, str(L.REPO))


def main() -> int:
    from models_v2.gl3v.lgbm_h22n import panel
    from models_v2.gl3v.t3 import eng
    from models_v2.gl3v.t3c3 import fit as f3
    from models_v2.gl3v.t3c7 import fit as f7
    mpr, mX, my, cols = L.build_matrix()
    pr, X, y, pcols = panel.build_matrix(L.R)
    ok = list(pcols) == cols
    k1, k2 = pd.MultiIndex.from_frame(pr[["date", "ticker"]]), pd.MultiIndex.from_frame(mpr[["date", "ticker"]])
    same_keys = len(k1) == len(k2) and bool((k1 == k2).all())
    eqX, eqy = np.array_equal(X, mX), np.array_equal(y, my)
    eqtp = bool((pr["tp"].to_numpy() == mpr["tp"].to_numpy()).all())
    print(f"столбцов {len(cols)}, порядок = проект: {ok}; пар h22 dev {len(mpr)}; ключи (порядок строк) совпали: {same_keys}; X побайтно: {eqX}; цель ln(y+1e-10) побайтно: {eqy}; t⁺: {eqtp}")
    print(f"макс. дата {mpr['date'].max().date()}, макс. t⁺ {mpr['tp'].max().date()} (≤ 2021-12-31: {mpr['tp'].max() <= L.CUT})")
    ok = ok and same_keys and eqX and eqy and eqtp
    spec = f3.noes_spec()
    for Y in L.YEARS:
        fit, es, test, _ = eng.make_split(pr, Y, spec)
        mf, mt = L.split(mpr, Y)
        e1, e2 = np.array_equal(np.asarray(fit), mf), np.array_equal(np.asarray(test), mt)
        print(f"шаг {Y}: fit {len(mf)} test {len(mt)}; fit = eng.make_split: {e1}; test = eng.make_split: {e2}; макс. t⁺ fit {mpr['tp'].to_numpy()[mf].max().astype('datetime64[D]')}; даты fit {len(np.unique(mpr['date'].to_numpy()[mf]))}, k(2 %) = {int(np.floor(0.02 * len(np.unique(mpr['date'].to_numpy()[mf])) + 0.5))}, дробная часть 0,02·n = {0.02 * len(np.unique(mpr['date'].to_numpy()[mf])) % 1:.3f}")
        ok = ok and e1 and e2
        for seed in L.SEEDS:
            for mono in (False, True):
                p1 = eng._params(spec, 22, seed, Y, int(spec["ntrees"][0]))
                if mono:
                    p1["monotone_constraints"] = f7.mono_vector(cols)
                p2 = L.params(cols, seed, mono)
                eq = p1 == p2
                if not eq:
                    print("  параметры различаются:", {k: (p1.get(k), p2.get(k)) for k in set(p1) | set(p2) if p1.get(k) != p2.get(k)})
                ok = ok and eq
    print("G1:", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
