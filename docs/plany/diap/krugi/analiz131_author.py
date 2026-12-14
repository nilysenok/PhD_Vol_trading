"""C131 author. Only audited saved views, no market loading or execution."""
from math import fsum, isfinite
import pandas as pd

from analiz131_author_tables import P, Q, H, PARTS, TICKERS, VIEWS, EPS, COLUMNS, finish, index, require
from analiz131_author_book import accounting, amounts
from analiz131_author_flow import flows, hour_counts, evenings, regimes, selection


def gates(t, m, control):
    rows = []
    statuses = set()
    primary, target, full = ("C131:" + name + ":T-S6" for name in ("PRIMARY", "TARGET", "FULL"))

    def add(key, test, lhs, rhs=0., op="GT", bound=EPS, *, low=False, count=False):
        diff = None if pd.isna(lhs) or pd.isna(rhs) else float(lhs) - float(rhs)
        oriented = None if diff is None else (-diff if op == "LE" else diff)
        if diff is not None:
            require(isfinite(diff), "nonfinite comparison")
        ok = diff is not None and {"LE": diff <= bound, "GE": diff >= bound, "GT": diff > bound}[op]
        if low or count and not ok:
            result, reason = "INCONCLUSIVE", "under_support"
        elif diff is None:
            result, reason = "INCONCLUSIVE", "undefined"
        elif ok:
            result, reason = "PASS", "met"
        else:
            result, reason = "FAIL", "inequality"
        if key != target:
            statuses.add(result)
        rows.append((key, test, lhs, rhs, diff, oriented, op, bound, result, reason))
        return result == "PASS"

    mt = m["T"]
    years = mt["years"]
    require(set(years) == {str(y) for y in range(2015, 2022)} and all(map(isfinite, years.values())),
            "annual Sharpe")
    screen = {
        "sharpe": add(primary, "sharpe", mt["sharpe_ew"], 1.5, "GE", 0.),
        "years": add(primary, "years", min(years.values()), 0., "GT", 0.),
        "measure": add(primary, "mera", mt["mera"], control["mera"], "LE", 0.),
        "drawdown": add(primary, "dd", mt["prosadka_pct"], control["prosadka_pct"], "GE", 0.),
        "without_best5": add(primary, "w5", mt["without_best5"], 1., "GE", 0.),
    }
    require(mt["primary_screen"] == screen and all(type(v) is bool for v in mt["primary_screen"].values()),
            "primary screen")
    fields = {"return": "dohodnost_pct", "days": "dolya_pribylnyh_dnej_pct", "dd": "prosadka_pct"}
    for test, field, goal in (("sharpe", "sharpe_ew", 2.06), ("return", fields["return"], 3.7),
                              ("dd", fields["dd"], -4.7), ("days", fields["days"], 61.4)):
        add(target, test, mt[field], goal, "GE", 0.)

    a = index(t["amount"], "p", "r", "route", "state")
    cell = index(t["cell"], "p", "r", "side", "hour", "regime")
    for r in PARTS:
        for p in Q:
            key = f"C131:PAIR:T-S6~{p}-S6:{r}"
            u, v = (cell[p, r, s, 0, "ALL"] for s in "UV")
            tests = [add(key, field + "_" + s, getattr(row, field), minimum, "GE", 0., count=True)
                     for s, row in (("U", u), ("V", v)) for field, minimum in (("dates", 20), ("tickers", 5))]
            add(key, "mean", u.mean, low=not all(tests))
            add(key, "spread", u.mean, v.mean, low=not all(tests))
        for p in ("DAY", "T"):
            key = f"C131:DAYLEG:{p}-S6:{r}"
            if p == "DAY":
                c = cell[p, r, "D", 0, "ALL"]
                add(key, "dates", c.dates, 20, "GE", 0., count=True)
                add(key, "tickers", c.tickers, 5, "GE", 0., count=True)
            row = a[p, r, "DAY", "ALL"]
            add(key, "x", row.x)
            add(key, "k", row.k)
    center = a["T", "R", "ALL", "ALL"]
    add(full, "x", center.x)
    add(full, "k", center.k)
    for p in (*Q, "REF118"):
        key = full + f"~{p}-S6"
        row = a[p, "R", "ALL", "ALL"]
        add(key, "x", center.x, row.x)
        add(key, "k", center.k, row.k)
        if p == "REF118":
            for test, field in fields.items():
                if test == "dd":
                    add(key, test, mt[field], m[p][field], "GE", -EPS)
                else:
                    add(key, test, mt[field], m[p][field])
            risk = t["risk"]
            sync_t, sync_p = (fsum(risk.loc[risk.p == name, "sync"]) for name in ("T", p))
            add(key, "sync", sync_t, sync_p, "GE", -EPS)
            for r in PARTS:
                add(key, "x_" + r, a["T", r, "ALL", "ALL"].x, a[p, r, "ALL", "ALL"].x)
    status = next(v for v in ("INCONCLUSIVE", "FAIL", "PASS") if v in statuses)
    return status, finish("gate", rows)


def analyse(saved_views):
    """Analyze the fixed first wave only. The caller verifies manifests before entry."""
    names = {f"C131:{p}-S6": p for p in ("CTRL", *P)}
    require(saved_views.keys() == names.keys(), "policy coverage")
    tables, metrics = {}, {}
    for key, p in names.items():
        group = saved_views[key]
        require(set(group) == (set(VIEWS) if p == "CTRL" else {"primary"}), "views")
        for view in group.values():
            require(set(view) == {"tables", "metrics", "metadata"}, "saved view schema")
        if p != "CTRL":
            tables[p], metrics[p] = group["primary"]["tables"], group["primary"]["metrics"]
    control = saved_views["C131:CTRL-S6"][VIEWS[-1]]["metrics"]
    raw = tables["T"]["positions"]
    calendar = pd.DatetimeIndex(raw.den.unique()).sort_values()
    dates = calendar[calendar.year >= 2015]
    require(len(dates) and calendar.min().year >= 2014 and dates.max() <= pd.Timestamp("2021-12-30"),
            "calendar boundary")
    out = {k: [] for k in COLUMNS}
    for p in P:
        item = tables[p]
        require(sorted(item["positions"].ticker.unique()) == TICKERS, "tickers")
        require(calendar.equals(pd.DatetimeIndex(item["source_calendar"].date)), "source calendar")
        flows(p, item, out["flow"])
    t = {"flow": finish("flow", out.pop("flow"))}
    events = {p: {} for p in P}
    grouped = {p: [] for p in P}
    for row in t["flow"].itertuples(index=False):
        grouped[row.p].append(row)
        if row.route == "DAY":
            events[row.p][row.i, row.at] = row
    hour_counts(tables, events, out)
    evenings(tables, t["flow"], dates, out["night"])
    ref = {}
    for p in reversed(P):
        accounting(p, tables[p], grouped[p], dates, out, ref)
    for k in ("trade", "daily", "risk"):
        t[k] = finish(k, out.pop(k))
    amounts(t["trade"], t["daily"], out)
    selection(events, t["trade"], regimes(raw), dates, out)
    for k, rows in out.items():
        if k != "gate":
            t[k] = finish(k, rows)
    status, t["gate"] = gates(t, metrics, control)
    return {"schema": "C131.analysis.v1", "status": status, "tables": {k: t[k] for k in COLUMNS}}
