"""Chronological, descriptive audit on frozen DEV results. No forecast production."""
import argparse
from breakdown import matched, decompose, exclusions
from hashlib import sha256
import numpy as np
import pandas as pd
from inputs import HERE, ENDS, H, ID, KEY, EPS, INPUTS, digest, gather, need

PROTOCOL = "437f39dac6f734791567ebb9a5643f4750b09857ad31be741a6df8f4c8d22a16"
FACTORS = {"W": 1, "Q": 1, "M": -1, "D": -1, "X": -1, "A": 1}
OUTCOMES = ("loss", "breadth", "joint")


def features(q, warm=False):
    """The input is strictly pre-outcome. No external-year columns are joined here."""
    need(q.block.str.contains("Q").all(), "future in quarter features")
    need((q.block.str[:4].astype(int) < q.branch.map(ENDS)).all(), "quarter after cut")
    if warm:
        q = q[q.block != "2015Q1"]
    q = q.sort_values("block")
    diff = q.loss-q.best
    fields = dict(M=("loss", "mean"), Q=("q", "sum"), D=("cost", "mean"),
                  X=("diff", "max"), history=("sha256", "".join))
    if "win" in q:
        fields.update(W=("win", "sum"), A=("active", "mean"), wave=("wave", "first"))
    t = q.assign(q=q.loss + EPS < q.best, cost=diff.clip(lower=0), diff=diff)
    f = t.groupby(ID).agg(**fields)
    f["history"] = f.history.map(lambda s: sha256(s.encode()).digest())
    if "wave" in f:
        f["ten"] = 844 + ((f.index.get_level_values("round") - 844)//10)*10
    return f


def panel(t, verdict, warm=False):
    quarter = t.block.str.contains("Q")
    f = features(t[quarter], warm)
    u = t[~quarter].set_index(ID)
    future = u[["loss", "best"]]
    if "win" in t:
        y = future.join(verdict[["breadth", "outer", "passed", "quarters", "total"]], on=KEY)
        y = y.assign(joint=(y.outer == 1) & (y.breadth >= 9))
    else:
        y = future.join(verdict.rename("breadth"))
    need(y.index.is_unique and y.index.sort_values().equals(f.index) and not y.isna().any().any(), "outcomes")
    return f.join(y).reset_index().assign(year=lambda x: x.branch.map(ENDS))


def limits(main, extended):
    rows = []
    for scope, data in [("main", main), ("extended", extended)]:
        for h in H:
            s = data[data.h == h]
            both = s.groupby("round")[["joint", "passed"]].min().sum()
            for year, x in s.groupby("year"):
                gate = x.quarters*4 >= x.total*3
                rows.append(dict(scope=scope, h=h, year=year, n=len(x), min_loss=x.loss.min(),
                                 min_joint=x.loc[x.joint, "loss"].min(), year_win=x.outer.sum(),
                                 width9=(x.breadth >= 9).sum(), joint=x.joint.sum(),
                                 both_joint=both.joint, quarter_gate=gate.sum(),
                                 max_w_joint=x.loc[x.joint, "quarters"].max(),
                                 max_w=x.quarters.max(), passed=x.passed.sum(), both_pass=both.passed))
    return pd.DataFrame(rows)


def transform(x, weight):
    """Weighted mid-CDF ranks and upper-decile mass, splitting cutoff ties proportionally."""
    _, ix = np.unique(x, return_inverse=True)
    mass = np.bincount(ix, weights=weight)
    rank = (mass.cumsum() - .5*mass)[ix]
    above = np.r_[0., mass[::-1].cumsum()[:-1]][::-1]
    take = ((.1 - above)/mass).clip(0, 1)[ix]*weight
    need(abs(take.sum() - .1) < 1e-10, "decile mass")
    return rank, take/take.sum()


def rho(x, y, w):
    if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return np.nan
    a, b = x-(w*x).sum(), y-(w*y).sum()
    return (w*a*b).sum() / np.sqrt((w*a*a).sum() * (w*b*b).sum())


def within(x, group, w):
    sizes = np.bincount(group, weights=w)
    total = np.bincount(group, weights=w*x)
    return x - total[group]/sizes[group]


def assess(x, dedup=False):
    # Lower QLIKE and larger breadth/joint are good. Ranks increase with quality.
    mass = 1/x.groupby("history").history.transform("size").to_numpy() if dedup else np.ones(len(x))
    w = mass/mass.sum()
    outcomes = {k: x[k].to_numpy(dtype=float) for k in OUTCOMES if k in x}
    sign = {"loss": -1, "breadth": 1, "joint": 1}
    yrank = {k: transform(sign[k]*a, w)[0] for k, a in outcomes.items()}
    wgroup = np.unique(x.W.to_numpy(), return_inverse=True)[1] if "W" in x else None
    for key, direction in FACTORS.items():
        if key not in x:
            continue
        v = x[key].to_numpy()
        rank, take = transform(direction*v, w)
        r = dict(factor=key, n=len(x), histories=x.history.nunique(), distinct=len(np.unique(v)),
                 selected=(take > 1e-10).sum())
        for name, a in outcomes.items():
            r["rho_"+name] = rho(rank, yrank[name], w)
            r["avg_"+name] = (w*a).sum()
            r["top_"+name] = (take*a).sum()
            r["gain_"+name] = sign[name]*((take-w)*a).sum()
            if key != "W" and wgroup is not None:
                r["fixed_W_"+name] = rho(within(rank, wgroup, w), within(yrank[name], wgroup, w), w)
        yield r


def evaluate(rows, scope, data, dedup=False, grouping=None):
    keys = ["h", "year"] + ([grouping] if grouping else [])
    for (h, year, *unit), x in data.groupby(keys):
        for result in assess(x, dedup):
            rows.append(dict(scope=scope, h=h, year=year, group=unit[0] if unit else "", **result))


def summary(table):
    measures = ["rho_loss", "gain_loss", "rho_breadth", "gain_breadth", "rho_joint", "gain_joint"]
    rows = []
    for (scope, h, year, factor), g in table.groupby(["scope", "h", "year", "factor"]):
        row = dict(scope=scope, h=h, year=year, factor=factor, groups=len(g))
        for c in measures:
            vals = g[c].dropna()
            if c.startswith("gain"):
                # Tied ranks on all candidates give the full population, not an actual comparison.
                vals = vals[g.loc[vals.index, "distinct"] > 1]
            row["n_"+c] = len(vals)
            row["median_"+c] = np.median(vals) if len(vals) else np.nan
            row["positive_"+c] = (vals > 1e-12).sum()
        rows.append(row)
    return pd.DataFrame(rows)


def strata(x):
    rows = []
    for (h, year, w), g in x.groupby(["h", "year", "W"]):
        rows.append(dict(h=h, year=year, W=w, n=len(g), loss=g.loss.mean(), breadth=g.breadth.mean(),
                         year_win=g.outer.sum(), joint=g.joint.sum(), passed=g.passed.sum(),
                         mean_quarter=g.M.mean(), mean_downside=g.D.mean()))
    return pd.DataFrame(rows)


def tables():
    need(digest(HERE/"GATES.md") == PROTOCOL, "protocol")
    index, old, prior, t, d = gather()
    yield "inventory.csv", index
    extended = panel(t, d)
    main = extended[extended["round"] >= 884]
    bound = limits(main, extended)
    need(not bound.both_pass.any(), "reassess ceiling")
    print("G1", len(index), "rounds,", len(d), "decisions,", d.passed.sum(), "partial passes")
    print(bound[bound.scope == "main"].to_string(index=False))
    yield "limits.csv", bound
    archives = panel(old, prior)
    anchors = archives[archives["round"] == 842]
    controls = set(zip(anchors.h, anchors.year, anchors.history))
    match = [(h, year, hist) in controls for h, year, hist in zip(archives.h, archives.year, archives.history)]
    tail = archives[~np.asarray(match)]
    warm = panel(t, d, warm=True)
    rows, families = [], []
    for name, s in [("main", main), ("extended", extended), ("legacy", archives)]:
        evaluate(rows, name, s)
        evaluate(rows, name+"_hist", s, dedup=True)
    evaluate(rows, "legacy_noncontrol", tail, dedup=True)
    evaluate(rows, "main_warm", warm[warm["round"] >= 884])
    evaluate(families, "waves", main, grouping="wave")
    evaluate(families, "tens", main, grouping="ten")
    evaluate(families, "legacy_rounds", archives, grouping="round")
    part = matched(main)
    evaluate(families, "sources", part, grouping="source")
    evaluate(families, "methods", part, grouping="method")
    yield "decomposition.csv", decompose(main, part, FACTORS)
    yield "blocks.csv", exclusions(t)
    families = pd.DataFrame(families)
    yield "rank.csv", pd.DataFrame(rows).drop(columns="group")
    yield "frequencies.csv", strata(main)
    yield "groups.csv", families
    yield "stability.csv", summary(families)
    yield "sources.csv", pd.DataFrame(sorted(INPUTS.items()), columns=["source", "sha256"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="create new tables once")
    args = parser.parse_args()
    outputs = dict(tables())
    checks = outputs["sources.csv"].to_csv(index=False, lineterminator="\n").encode()
    code = [HERE/name for name in ("audit.py", "inputs.py", "breakdown.py")]
    version = sha256(b"".join(path.read_bytes() for path in code)).hexdigest()[:12]
    for name, tbl in outputs.items():
        tbl = tbl.assign(status="DEV_audit", code=version, inputs=sha256(checks).hexdigest()[:12])
        buf = tbl.to_csv(index=False, float_format="%.10f", lineterminator="\n").encode()
        path = HERE / name
        if args.write:
            with path.open("xb") as file:
                file.write(buf)
        need(path.read_bytes() == buf, name)
    print("G3 tables consistent")


if __name__ == "__main__":
    main()
