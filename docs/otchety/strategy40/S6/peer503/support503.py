"""Independent checks for the aggregate S5-03 report. No path to a market source."""
from fractions import Fraction
from math import gcd
import pandas as pd

PARTS = ("R1", "R2")
PREFIXES = ("", "E_")
BASE = dict(A="AP", B="BP", C="CP", AP="Q", BP="Q", CQ="Q", CP="CQ")
DIRECT = "ABC"
COMPARISONS = tuple(BASE) + ("A_visits", "B_visits", "C_visits", "CP_direct",
                             "CP_reverse", "A_B", "A_C", "B_C")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def integral(x):
    return not pd.isna(x) and 0 <= x == int(x)


def validate(r):
    """The exact ratio is defined even on small samples, but not without a matched cell."""
    for k in ("cells", "common", "weight"):
        require(integral(r[k]), k)
    require(r["common"] <= min(r["cells"], r["weight"]), "common")
    enough = True
    for side in ("yes_", "no_"):
        for field in ("dates", "tickers", "n"):
            x, y = [r[side+s+field] for s in ("raw_", "matched_")]
            require(integral(x) and integral(y) and x >= y, "size")
            require(x <= r[side+"raw_n"] and y <= r[side+"matched_n"], "distinct")
        loss = r[side+"loss"]
        raw = r[side+"raw_n"]
        left = r[side+"matched_n"]
        require(left >= r["weight"] and bool(left) == bool(r["weight"]), "weight")
        require((pd.isna(loss) if not raw else loss == 1-left/raw), "loss")
        enough &= r[side+"matched_dates"] >= 20 and r[side+"matched_tickers"] >= 5
    require(r["status"] == ("SUPPORTED" if enough else "INSUFFICIENT"), "coverage")
    require((r["weight"] == 0) == (r["common"] == 0), "denominator")
    for field in ("num", "den", "sign", "contrast"):
        require(pd.isna(r[field]) == (r["weight"] == 0), "missing "+field)
    if not r["weight"]:
        return None
    n, d = int(r["num"]), int(r["den"])
    require(d > 0 and gcd(n, d) == 1 and str(n) == r["num"] and str(d) == r["den"], "ratio")
    require((n > 0)-(n < 0) == r["sign"] and n/d == r["contrast"], "sign")
    return Fraction(n, d)


def decomposed(rows):
    """CP layers include order, so the two ordered portions must reconstruct the pooled ratio."""
    whole, left, right = [rows[k] for k in ("CP", "CP_direct", "CP_reverse")]
    for col in ("weight", "common", "cells", "yes_raw_n", "no_raw_n", "yes_matched_n", "no_matched_n"):
        require(whole[col] == left[col]+right[col], "partition "+col)
    def weighted(r):
        return r["weight"]*(validate(r) or Fraction())
    require(weighted(whole) == weighted(left)+weighted(right), "exact record split")
    return all(r["status"] == "SUPPORTED" for r in (whole, left, right))


def nested(base, detail):
    for side in ("yes", "no"):
        for m in ("n", "dates", "tickers"):
            k, j = side+"_raw_"+m, side+"_matched_"+m
            require(detail[k] == base[k] and detail[j] <= base[j], "visit support "+side)
    require(base["weight"] >= detail["weight"] and base["cells"] <= detail["cells"], "refinement")


def summary(row, deleted):
    flips, lost = [], []
    for k, r in sorted(deleted.items()):
        if r["status"] != "SUPPORTED":
            lost.append(k)
        if r["weight"] and row["weight"] and r["sign"] != row["sign"]:
            flips.append(k)
    return dict(counts=[int(row[x+"_matched_n"]) for x in ("yes","no")],
                days=[int(row[x+"_matched_dates"]) for x in ("yes","no")],
                papers=[int(row[x+"_matched_tickers"]) for x in ("yes","no")],
                raw=[int(row[x+"_raw_n"]) for x in ("yes","no")],
                weight=int(row["weight"]), common=int(row["common"]),
                bps=row["contrast"]*10000 if row["weight"] else None,
                status=row["status"], unsupported=lost, flips=flips)


def read_strata(frames, omitted, near):
    def index(frame, keys, n):
        require(len(frame)==n and not frame.duplicated(keys).any(), "unique support")
        return frame.set_index(keys).to_dict("index")
    main=index(frames["support"], ["book","part"], 60)
    deletions=index(frames["exclusions"], ["book","part","excluded"], 1230)
    papers=set(frames["ticker_year"].t)
    require(len(papers)==17, "companies")
    result={}
    for prefix in PREFIXES:
        for part in PARTS:
            years = range(2015,2019) if part=="R1" else range(2019,2022)
            axes = sorted(papers | set(map(str,years)))
            subsets={}
            for name in COMPARISONS:
                book=prefix+name
                main_row=main[book,part]
                omitted_rows={k:deletions[book,part,k] for k in axes}
                for key,r in [(None, main_row), *omitted_rows.items()]:
                    validate(r)
                    subsets.setdefault(key,{})[name]=r
                    if key is None:
                        if name in ("A_B","A_C","B_C"):
                            require(r["left"]==r["yes_raw_n"] and r["right"]==r["no_raw_n"], "pair counts")
                        continue
                    if name.endswith(("_visits","_direct","_reverse")):
                        require(pd.isna(r["net"]) and pd.isna(r["x"]), "partial support")
                        continue
                    if name in DIRECT:
                        a,b=book,book+"R"
                    elif name in BASE:
                        a,b=book,prefix+BASE[name]
                    else:
                        a,b=(prefix+k for k in name.split("_"))
                    for col in ("net","x"):
                        near(omitted[a,part,key,col]-omitted[b,part,key,col], r[col], "omitted "+col)
                result[book+"_"+part]=summary(main_row,omitted_rows)
            for key,rows in subsets.items():
                has_power=decomposed(rows)
                if key is None:
                    result[prefix+"CP_"+part]["complete"]=has_power
                for center in DIRECT:
                    nested(rows[center], rows[center+"_visits"])
    return result
