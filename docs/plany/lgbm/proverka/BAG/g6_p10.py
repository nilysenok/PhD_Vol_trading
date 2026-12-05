"""G6: правило приёма П10 моим кодом (четыре условия числом), его строгость (неравенство Йенсена: BAG не хуже среднего одиночных по построению), условие (4) моим мутантом-утечкой."""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bag_lib as L  # noqa: E402
import bag_world as W  # noqa: E402


def main() -> int:
    st = pickle.load(open(L.SCR / "g4_state.pkl", "rb"))
    S, A = st["S"], st["A"]
    pr, X, ylog, cols = L.build_matrix()
    w = W.World(pr)
    D = w.D
    no20 = (D["date"].dt.year != 2020).to_numpy()
    m = {k: w.m17(v) for k, v in S.items() if k in ("ENS.K", "BAG", "BAGh1", "BAGh2", "ENSK1.K", "BAGK1")}
    singles = A["M17_dev"].to_numpy()
    med, mean, sd = float(np.median(singles)), float(singles.mean()), float(singles.std(ddof=1))
    c1 = m["BAG"] <= med
    dh = 100 * (m["BAGh1"] - m["BAGh2"]) / m["BAG"]
    c2 = abs(dh) <= 1.0
    e_no20 = 100 * (1 - w.m17(S["BAG"], no20) / w.m17(S["ENS.K"], no20))
    c3 = e_no20 >= -1.0
    print(f"П10 (1): М17 BAG {m['BAG']:.6f} ≤ медианы одиночных {med:.6f}: {c1}; запас {100 * (1 - m['BAG'] / med):.3f} % М17 = {(med - m['BAG']) / sd:.2f} sd одиночных (sd {sd:.6f}); к среднему одиночных {mean:.6f}: запас {100 * (1 - m['BAG'] / mean):.3f} %")
    print(f"П10 (2): М17(половина b 1–8) {m['BAGh1']:.6f}, (b 9–16) {m['BAGh2']:.6f}; разность {dh:+.4f} % М17 BAG; |·| ≤ 1 %: {c2}")
    print(f"П10 (3): эффект BAG к ENS.K без 2020 года (по дате прогноза) {e_no20:+.4f} % ≥ −1 %: {c3}")
    # (4) мой мутант-утечка: check_window отказывает на обеих утечках (обучение мутантов — g5)
    fit, test = L.split(pr, 2020)
    caught = []
    for nm, extra in (("A: пары блока 2019 (t⁺ ≤ 31.12.2019)", np.flatnonzero(((pr["tp"] <= pd.Timestamp(2019, 12, 31)) & (pr["tp"] > pd.Timestamp(2018, 12, 31))).to_numpy())),
                      ("B: строки 2020 года (первая половина) в обучении", np.flatnonzero(((pr["date"].dt.year == 2020) & (pr["date"] <= pd.Timestamp(2020, 6, 30))).to_numpy()))):
        try:
            L.check_window(pr, np.union1d(fit, extra), test, 2020)
            caught.append((nm, False))
        except ValueError:
            caught.append((nm, True))
    c4 = all(c for _, c in caught)
    print(f"П10 (4): мой мутант-утечка ловится моим check_window: {caught}; чистый шаг 2020 пропускается: {L.check_window(pr, fit, test, 2020) is None}")
    # строгость: Йенсен до слоёв — QLIKE выпукл по ln F ⇒ М17 строки (ансамбль до слоёв) не хуже среднего одиночных
    pre = lambda spec3, specm: w.stages(w.lnf(spec3, "F3"), w.lnf(specm, "MON"))["ENS"]  # noqa: E731
    bag_pre = w.m17(pre([("main", s, b) for s in L.SEEDS for b in range(1, 17)], [("main", s, b) for s in L.SEEDS for b in range(1, 17)]))
    sing_pre = [w.m17(pre([("main", s, b) for s in L.SEEDS], [("main", s, b) for s in L.SEEDS])) for b in range(1, 17)]
    print(f"строгость: до слоёв (ансамбль ENS) М17 BAG {bag_pre:.6f} ≤ среднего одиночных {np.mean(sing_pre):.6f} (Йенсен: выполняется всегда), медианы {np.median(sing_pre):.6f}: условие (1) почти не отличается от тождества; "
          f"после слоёв запас к среднему {100 * (1 - m['BAG'] / mean):.3f} %")
    eff = 100 * (1 - m["BAG"] / m["ENS.K"])
    print(f"R2-справочно: эффект к ENS.K {eff:+.4f} %; К1: BAGK1 {m['BAGK1']:.6f} против ENSK1.K {m['ENSK1.K']:.6f} = {100 * (1 - m['BAGK1'] / m['ENSK1.K']):+.4f} %")
    print("П10 в целом:", "все четыре выполнены" if (c1 and c2 and c3 and c4) else "НЕ выполнены", f"(1) {c1}, (2) {c2}, (3) {c3}, (4) {c4}")
    return 0 if (c1 and c2 and c3 and c4) else 1


if __name__ == "__main__":
    sys.exit(main())
