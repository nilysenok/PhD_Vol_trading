"""L2: неустойчивость схемы W3_RiskParity для S5 C и S5 D (П2, п. 2).

Шарп S5 по W3_RiskParity (формула stage5b, регуляризация 1e-10·I, 100 итераций) пересчитывается:
  а) при шуме 1e-15 в ковариации, 20 зёрен (регуляризация 1e-10);
  б) при регуляризации 1e-12, 1e-11, 1e-10, 1e-9 без шума.
Ранг ковариации обучающей выборки — по годам теста 2023–2025.

python3 scripts/diap/l2_w3_shum.py [--pisat] [--podhody CD]  → docs/plany/diap/tables/l2_w3_neustojchivost.csv
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l2_vesa as V  # noqa: E402
import l2_yadro as Y  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = Y.ROOT / "docs/plany/diap/tables"
SHUM, ZERNA, REGS = 1e-15, range(20), (1e-12, 1e-11, 1e-10, 1e-9)
SCH = "W3_RiskParity"


def sharpe_w3(d, rf, **kw):
    return Y.metrics(V.portfolio_weighted(d, rf, SCH, **kw))["sharpe"]


def rangi(d):
    """Ранг выборочной ковариации обучающих чистых доходностей по годам теста."""
    net, _ = V.wide_net(d)
    return {y: int(np.linalg.matrix_rank(net[net.index < pd.Timestamp(f"{y}-01-01")].cov().values))
            for y in Y.OOS_YEARS[1:]}


def stroki(st, a, d, rf):
    p = {"strategiya": st, "podhod": a}
    sh = [(z, sharpe_w3(d, rf, rng=np.random.default_rng(z), shum=SHUM)) for z in ZERNA]
    rg = [(r, sharpe_w3(d, rf, reg=r)) for r in REGS]
    v = np.array([s for _, s in sh])
    out = [{**p, "tip": "shum_1e-15", "klyuch": z, "sharpe": s} for z, s in sh]
    out += [{**p, "tip": "regulyarizaciya", "klyuch": f"{r:.0e}", "sharpe": s} for r, s in rg]
    out.append({**p, "tip": "svodka_shum", "klyuch": "min/max/mediana/n", "sharpe": np.nan, "min": v.min(),
                "max": v.max(), "mediana": float(np.median(v)), "n": len(v),
                "rangi": str(rangi(d)), "pechat_shema": Y.metrics(V.portfolio_weighted(d, rf, SCH))["sharpe"]})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--podhody", default="CD")
    ap.add_argument("--pisat", action="store_true")
    args = ap.parse_args(argv)
    rf = Y.load_rf_stored()
    rows = []
    for a in args.podhody:
        r = stroki("S5", a, Y.load_pos(a, "S5"), rf)
        rows += r
        s = r[-1]
        print(f"S5 {a}: W3 при шуме 1e-15 ({s['n']} зёрен) {s['min']:.3f}…{s['max']:.3f}, медиана {s['mediana']:.3f}; "
              f"по формуле {s['pechat_shema']:.3f}; ранги {s['rangi']}; регуляризация "
              + ", ".join(f"{x['klyuch']}: {x['sharpe']:.3f}" for x in r if x["tip"] == "regulyarizaciya"))
    if args.pisat:
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).round(4).to_csv(OUT / "l2_w3_neustojchivost.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
