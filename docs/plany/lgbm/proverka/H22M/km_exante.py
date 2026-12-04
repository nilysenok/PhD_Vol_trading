"""G2 (дополнение, описательно): внутригодовые отмены без фактов в базе (ex post из файла проекта): 2020-06-24, 2020-07-01 (объявлены 03.06.2020), 2022-05-03, 2022-05-10 (закрыты 19.04.2022), 2022-06-13 (закрыт 03.06.2022) — по W5, не перепроверено.
Считаются ТОЛЬКО: даты d, у которых t⁺ в календаре на d зависит от этих дней; число строк; смена категории цели; потолок вклада календарного слоя (CAL−CAP) на этих строках. Ряды и М17 нового календаря не считаются."""
import pickle
import sys

import numpy as np
import pandas as pd

P = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22M"
sys.path.insert(0, P)
import km_own as Q  # noqa: E402
import km_cal as KC  # noqa: E402
import km_strange as KS  # noqa: E402


def main():
    S = pickle.load(open(Q.SCR + "own_full_k.pkl", "rb"))
    D, st = S["D"], S["S"]["main"]
    cal, *_ = KC.default_cal(True)
    exp = Q.read_exp()
    cases = [("2020-06-24", "2020-06-03"), ("2020-07-01", "2020-06-03"), ("2022-05-03", "2022-04-19"), ("2022-05-10", "2022-04-19"), ("2022-06-13", "2022-06-03")]
    du = [pd.Timestamp(x) for x in np.unique(D["date"].to_numpy("datetime64[ns]"))]
    aff, catch = set(), set()
    for x, known in cases:
        x, known = pd.Timestamp(x), pd.Timestamp(known)
        for d, vis in cal.sweep([d for d in du if d.year == x.year and d < known]):
            tp = KC.target_of(d, vis)
            if pd.isna(tp):
                continue
            v2 = np.sort(np.append(vis, np.datetime64(x, "ns")))
            t2 = KC.target_of(d, v2)
            if t2 != tp:
                aff.add(d)
                ev = Q.exp_visible(exp, d)
                if Q.cat2([pd.Timestamp(tp)], ev)[0] != Q.cat2([pd.Timestamp(t2)], ev)[0]:
                    catch.add(d)
    mk = D["date"].isin(list(aff)).to_numpy()
    mc = D["date"].isin(list(catch)).to_numpy()
    q_cap, q_cal = KS.qrow(D, st["CAP"]), KS.qrow(D, st["CAL"])
    print(f"дат d, у которых t⁺ зависит от этих дней (в календаре, который «знает» отмену заранее): {len(aff)} ({sorted(str(a.date()) for a in aff)[0]} … {sorted(str(a.date()) for a in aff)[-1]}); строк {int(mk.sum())} из {len(D)} ({mk.mean() * 100:.2f} %)")
    print(f"из них дат со сменой категории цели: {len(catch)}, строк {int(mc.sum())}")
    print(f"потолок: вклад календарного слоя (CAL−CAP, «+» = слой ухудшает) на этих строках в М17 ENS.K: {KS.contrib(D, q_cal, q_cap, mk):+.6f}; на строках со сменой категории: {KS.contrib(D, q_cal, q_cap, mc):+.6f}")
    print("по годам d:", pd.Series(D["date"].dt.year.to_numpy()[mk]).value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
