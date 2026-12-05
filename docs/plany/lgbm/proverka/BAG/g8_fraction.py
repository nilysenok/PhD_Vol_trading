"""G8 (после просмотра п. 1–3): чувствительность к доле выбрасываемых дат на шаге 2020, зерно 42, b = 1…8 на член. «Плохо» = М17 2020 ансамбля (½ F3_b + ½ MON_b под слоями; остальные шаги — полный набор зерна 42)
> 1,10 × М17 2020 той же конструкции при b = 0. Доли: 0,25 % (сверх задания), 1 %, 2 % (из основного счёта), 5 %."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bag_lib as L  # noqa: E402
import bag_world as W  # noqa: E402
from g5_pit_mutants import m17_raw  # noqa: E402

ME = L.REPO / "docs/plany/lgbm/proverka/BAG"


def main() -> int:
    pr, X, ylog, cols = L.build_matrix()
    w = W.World(pr)
    y20 = (w.D["date"].dt.year == 2020).to_numpy()
    _, test = L.split(pr, 2020)
    base_f3, base_mo = w.lnf_steps("F3", 42, {}), w.lnf_steps("MON", 42, {})
    S0 = w.stages(base_f3, base_mo)["CAL"]
    ref = w.m17(S0, y20)
    fit, _ = L.split(pr, 2020)
    nd = len(np.unique(pr["date"].to_numpy()[fit]))
    rows = []
    print(f"b = 0 (полный набор), зерно 42, ансамбль под слоями: М17 2020 = {ref:.4f}; порог «плохо» > {1.10 * ref:.4f}; F3 сам {m17_raw(pr, test, np.load(L.path_of('full', 'F3', 2020, 42, 0))):.4f}, MON сам {m17_raw(pr, test, np.load(L.path_of('full', 'MON', 2020, 42, 0))):.4f}")
    for label, tag, frac in (("0,25 % дат", "f0025", 0.0025), ("1 % дат", "f01", 0.01), ("2 % дат", "main", 0.02), ("5 % дат", "f05", 0.05), ("2 % случайных СТРОК (контроль схемы)", "r02", 0.02)):
        k = int(np.floor(frac * (len(fit) if tag == "r02" else nd) + 0.5))
        if not all(L.path_of(tag, m, 2020, 42, b).exists() for m in L.MEMBERS for b in range(1, 9)):
            print(f"{label}: обучения не готовы — пропуск")
            continue
        vals, f3s, mos, fl3, flm = [], [], [], [], []
        for b in range(1, 9):
            st = {2020: (tag, b)}
            f3, mo = w.lnf_steps("F3", 42, st), w.lnf_steps("MON", 42, st)
            vals.append(w.m17(w.stages(f3, mo)["CAL"], y20))
            fl3.append(f3)
            flm.append(mo)
            f3s.append(m17_raw(pr, test, np.load(L.path_of(tag, "F3", 2020, 42, b))))
            mos.append(m17_raw(pr, test, np.load(L.path_of(tag, "MON", 2020, 42, b))))
        avg = w.m17(w.stages(np.mean(fl3, axis=0), np.mean(flm, axis=0))["CAL"], y20)
        vals = np.array(vals)
        rows.append({"доля": label, "дат_выбрасывается_k": k, "из_дат": nd, "плохо_из_8": int((vals > 1.10 * ref).sum()), "M17_2020_min": vals.min(), "медиана": float(np.median(vals)), "max": vals.max(),
                     "среднее_по_8_ln (мини-BAG)": avg, "F3_сам_среднее": float(np.mean(f3s)), "MON_сам_среднее": float(np.mean(mos)), "лучше_полного_из_8": int((vals < ref).sum())})
        print(rows[-1], "\n   M17 2020 по b=1…8:", np.round(vals, 4).tolist())
    T = pd.DataFrame(rows)
    print(T.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    T.to_csv(ME / "PROV_G8_dolya.csv", index=False, float_format="%.6f")
    return 0


if __name__ == "__main__":
    sys.exit(main())
