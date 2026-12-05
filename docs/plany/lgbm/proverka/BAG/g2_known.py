"""G2: известный ответ. Мои 30 обучений b = 0 (весь набор строк) = сохранённые ряды T3c3.NOES / T3c11.M22; мой конвейер слоёв на моих рядах: ENS.K 0,434424, ENSK1.K 0,417082."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bag_lib as L  # noqa: E402
import bag_world as W  # noqa: E402


def main() -> int:
    pr, X, ylog, cols = L.build_matrix()
    w = W.World(pr)
    ok = True
    for member, stem in (("F3", "T3c3.NOES"), ("MON", "T3c11.M22")):
        for s in L.SEEDS:
            mine = np.log(L.f_of(w.raw_all("full", member, s, 0)[w.pos]))
            d = np.abs(mine - w.saved_seed(stem, s))
            print(f"{member} s{s}: max |Δ ln F| = {d.max():.3e} на {len(d)} строках; строк с Δ > 0: {int((d > 0).sum())}")
            ok = ok and d.max() <= 1e-9
    lf3, lmo = w.lnf([("full", s, 0) for s in L.SEEDS], "F3"), w.lnf([("full", s, 0) for s in L.SEEDS], "MON")
    S = w.stages(lf3, lmo)
    S0 = w.stages(w.saved_member("T3c3.NOES"), w.saved_member("T3c11.M22"))
    m = w.m17(S["CAL"])
    dd = float(np.abs(np.log(S["CAL"]) - np.log(S0["CAL"])).max())
    print(f"ENS.K (мои обучения, мои слои): М17 dev = {m:.9f} (ожидается 0,434424 ±5e-7); max |Δ ln F| к ENS.K на сохранённых рядах = {dd:.3e}")
    ok = ok and abs(m - 0.434424) <= 5e-7 and dd <= 1e-9
    g2 = w.g2_k1()
    k1 = W.K.layer(S["CAL"], g2)
    mk = w.m17(k1)
    dk = float(np.abs(np.log(k1) - np.log(w.f_ensk1_project)).max())
    print(f"ENSK1.K (мой слой K1 поверх моего ENS.K): М17 dev = {mk:.9f} (ожидается 0,417082 ±5e-7); max |Δ ln F| к ряду ENSK1.K проекта = {dk:.3e}; строк g2 > 0: {int((g2 > 0).sum())}")
    ok = ok and abs(mk - 0.417082) <= 5e-7 and dk <= 1e-9
    print("по годам ENS.K:", {Y: round(v, 6) for Y, v in w.by_year(S["CAL"]).items()})
    print("G2:", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
