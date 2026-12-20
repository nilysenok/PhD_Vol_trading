"""Exploratory attribution after the initial rank comparison."""
import re
import numpy as np
import pandas as pd
from inputs import BASE, ENDS, need, digest


def matched(main):
    # Source in each of 8 blocks is predefined on the registration cards, not inferred from losses.
    names = {}
    for packet in (7, 8, 9, 10):
        p = BASE / f"waves_1134/CARDS{packet}.md"
        digest(p)
        for k, name in re.findall(r"^\|(\d{4})\|([^|]+)\|", p.read_text(), re.M):
            names[int(k)] = name
    need(sorted(names) == list(range(1434, 1634)), "cards 1434-1633")
    need(len(set(names.values())) == 25, "all controls")
    need(all(name == names[1434 + (k-1434) % 25] for k, name in names.items()), "aligned sources")
    z = main[main["round"] >= 1434]
    return z.assign(source=z["round"].map(names), method=(z["round"]-1434)//25+1)


def decompose(main, part, factors):
    """Split total rank correlation into additive between-group and within-group terms."""
    rows = []
    for label, z in (("wave", main), ("ten", main), ("source", part), ("method", part)):
        for (h, year), g in z.groupby(["h", "year"]):
            s = g[list(factors) + ["loss", "breadth"]].rank()
            s = (s - s.mean()) / s.std(ddof=0)
            center = s.groupby(g[label]).transform("mean")
            resid = s - center
            for key, direction in factors.items():
                for outcome, val in [("loss", -1), ("breadth", 1)]:
                    scale = direction*val
                    total = scale*(s[key]*s[outcome]).mean()
                    between = scale*(center[key]*center[outcome]).mean()
                    within = scale*(resid[key]*resid[outcome]).mean()
                    if np.isnan(total):
                        continue
                    need(abs(total-between-within) < 1e-12, "covariance")
                    rows.append(dict(grouping=label, h=h, year=year, factor=key, outcome=outcome,
                                     n=len(g), total=total, between=between, within=within))
    return pd.DataFrame(rows)


def exclusions(t):
    """Separate price of misses from savings on wins and count which constraints bind."""
    rows = []
    s = t[t["round"] >= 884].copy()
    s["year"] = s.branch.map(ENDS)
    s["saving"] = (-s.gap).clip(lower=0)
    s["cost"] = s.gap.clip(lower=0)
    for (h, year, block), g in s.groupby(["h", "year", "block"]):
        q = g.q_ok == 1
        e = g.rmse_ok == 1
        a = g.mae_ok == 1
        k = g.active >= 9
        need(np.array_equal(q & e & a & k, g.win), block)
        need(abs(g.cost.mean()-g.saving.mean()-g.gap.mean()) < 1e-12, block)
        rows.append(dict(h=h, year=year, block=block, n=len(g), best_control=g.best_control.iloc[0],
                         best_loss=g.best.iloc[0], min_loss=g.loss.min(), q_win=q.sum(),
                         rmse_miss_if_q=(q & ~e).sum(), mae_miss_if_q=(q & ~a).sum(),
                         inactive_if_q=(q & ~k).sum(), inactive=(~k).sum(), wins=g.win.sum(),
                         cost=g.cost.mean(), saving=g.saving.mean(), gap=g.gap.mean()))
    return pd.DataFrame(rows)
