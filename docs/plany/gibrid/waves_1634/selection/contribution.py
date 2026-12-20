"""Exploratory attribution by exact covariance. All original quarters retain equal weights."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from inputs import HERE, ENDS, need, series, sources


def split(x, y):
    """corr(sum x_j, y) as a sum of contributions using one common denominator."""
    total = x.sum(axis=1)
    den = total.std(ddof=0)*y.std(ddof=0)
    need(den > 0, "positive variance")
    terms = ((x-x.mean(axis=0))*(y-y.mean())[:, None]).mean(axis=0)/den
    check = ((total-total.mean())*(y-y.mean())).mean()/den
    need(abs(terms.sum()-check) < 1e-12, "covariance")
    return terms


def contribution(t):
    records = []
    for (branch, h), g in t.groupby(["branch", "h"]):
        y = ENDS[branch]
        before = g[g.block.str.contains("Q")]
        after = g[g.block == str(y)].set_index("round").sort_index()
        price = before.pivot(index="round", columns="block", values="gap")
        need(price.index.equals(after.index) and (price.columns.str[:4].astype(int) < y).all(), "dates")
        wins = before.pivot(index="round", columns="block", values="win")
        cost = price.clip(lower=0)
        data = pd.DataFrame(dict(h=h, year=y, block=price.columns,
                                 share_cost=(cost.sum()/cost.to_numpy().sum()).to_numpy()))
        target = -after.loss.rank().to_numpy()
        for name, mat in (("W", wins), ("M", -price), ("D", -cost)):
            terms = split(mat.to_numpy(), target)
            data["part_"+name] = terms
            data["total_"+name] = terms.sum()
        records.append(data)
    return pd.concat(records, ignore_index=True).sort_values(["h", "year", "block"])


def main():
    ix = sources()
    t, _, _ = series(ix[ix["round"] >= 884])
    version = sha256(Path(__file__).read_bytes()+(HERE/"inputs.py").read_bytes()).hexdigest()[:12]
    result = contribution(t).assign(status="DEV_audit", code=version)
    data = result.to_csv(index=False, float_format="%.10f", lineterminator="\n").encode()
    file = HERE/"contribution.csv"
    if sys.argv[1:] == ["--write"]:
        with file.open("xb") as stream:
            stream.write(data)
    need(file.read_bytes() == data, "quarter contributions")
    print("All 48 quarter contributions verified")


if __name__ == "__main__":
    main()
