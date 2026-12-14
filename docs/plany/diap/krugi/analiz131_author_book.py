"""Per-date and per-campaign accounting without execution or re-ranking."""
from collections import Counter, defaultdict
from math import fsum, isfinite
import pandas as pd

from analiz131_author_tables import P, PARTS, TICKERS, equal, index, part, require


def risk_path(values):
    high, peak, running, worst = None, None, 0., 0.
    interval = None, None
    for d, net in values:
        running += net
        if high is None or running > high:
            high, peak = running, d
        if running - high < worst:
            worst, interval = running - high, (peak, d)
    return interval, worst


def accounting(p, table, flows, dates, out, ref):
    rate = index(table["rate"], "date")
    span = {d: (d - dates[j-1]).days if j else 1 for j, d in enumerate(dates)}
    cash = index(table["dni"], "ticker", "den")
    positions = table["positions"]
    present = set(positions[["ticker", "den"]].drop_duplicates().itertuples(index=False, name=None))
    require(present <= cash.keys(), "missing financial day")
    require(all((i, d) in present or (q.net == q.eksp == q.komissiya == 0)
                for (i, d), q in cash.items()), "absent bar money")
    negatives = Counter(d for (i, d), v in cash.items() if v.net < 0)
    ranks = index(table["best5_ranking"], "trade_id")
    selected = index(table["best5_selected"], "trade_id")
    records = index(table["trades"], "trade_id")
    require(records.keys() == ranks.keys() and set(selected) == {
        k for k, row in ranks.items() if row.removed}, "ranking coverage")
    require(sorted(r.rank for r in ranks.values()) == list(range(1, len(records)+1)), "ranking ids")
    entries = {(row.i, row.entry): row for row in flows if row.own == "filled"}
    require(len(entries) == len(records), "trade coverage")
    days = {}
    campaigns = {}
    fee, daily_fee = defaultdict(list), defaultdict(list)
    for row in table["ledger"].itertuples():
        fee[row.ticker, row.source_id].append(row.fee)
        daily_fee[row.ticker, row.timestamp.normalize()].append(row.fee)
    for key, tr in records.items():
        rank = ranks[key]
        i, entry = tr.ticker, tr.vhod
        ev = entries[i, entry]
        require((i, entry) == (rank.ticker, rank.vhod) and rank.removed == (rank.rank <= len(selected)),
                "ranking link")
        equal(rank.rezultat, tr.rezultat, "ranking net")
        require(tr.vyhod == ev.exit or (pd.isna(tr.vyhod) and pd.isna(ev.exit)), "exit link")
        start = entry.normalize()
        last = dates[-1] if pd.isna(ev.exit) else ev.exit.normalize()
        require(start in span and last in span, "trade calendar")
        k = i, start
        require(k not in campaigns, "duplicate purchase")
        campaigns[k] = (ev, tr, rank)
        for d in dates[dates.get_loc(start):dates.get_loc(last)+1]:
            require((i, d) not in days, "overlapping campaigns")
            days[i, d] = k
    vectors = defaultdict(list)
    for i in TICKERS:
        values = {}
        for d in dates:
            day = cash.get((i, d))
            net, commission, exp = (day.net, day.komissiya, day.eksp) if day else (0., 0., 0.)
            require(all(map(isfinite, (net, commission, exp))) and 0 <= exp <= 1, "day values")
            equal(commission, fsum(daily_fee.get((i, d), ())), "daily fee")
            rf = exp * rate[d,].rate * span[d] / 365
            require(isfinite(rf), "daily rate")
            k = days.get((i, d))
            if k:
                buy, route = k[1], campaigns[k][0].route
                vectors[k].append((d, net, commission, net - rf))
            else:
                require(net == commission == exp == 0, "orphan day")
                buy, route = None, None
            values[d] = (buy, route, net, commission, exp, rf, net-rf)
        interval, dd = risk_path((d, v[2]) for d, v in values.items())
        if p == "REF118":
            ref[i] = interval
        peak, bottom = interval
        sync = []
        for d, v in values.items():
            inside = bool(peak is not None and peak < d <= bottom)
            contribution = v[2] if inside and negatives[d] >= 3 else 0.
            sync.append(contribution)
            out["daily"].append((p, i, d, *v, negatives[d], inside, contribution))
        out["risk"].append((p, i, peak, bottom, dd, fsum(x for x in sync if x > 0),
                            fsum(x for x in sync if x < 0), fsum(sync), interval != ref[i]))
    for (i, d), (ev, tr, rank) in campaigns.items():
        path = vectors[i, d]
        total_fee = fsum(fee[i, ev.source])
        equal(total_fee, fsum(v[2] for v in path), "commission identity")
        equal(tr.rezultat, fsum(v[1] for v in path), "trade identity")
        x = [fsum(v[3] for v in path if part(v[0]) == r) for r in PARTS]
        out["trade"].append((p, i, d, ev.route, ev.entry, ev.exit, tr.rezultat, total_fee,
                             rank.rank, rank.removed, 0. if rank.removed else tr.rezultat, *x))


def amounts(trade, daily, out):
    sums = {}
    for p in P:
        rows = list(trade.loc[trade.p == p].sort_values(["d", "i"]).itertuples())
        days = list(daily.loc[(daily.p == p) & daily.buy.notna()].sort_values(["d", "i"]).itertuples())
        status = {(v.i, v.d): "OPEN" if pd.isna(v.exit) else "CLOSED" for v in rows}
        for r in ("R", *PARTS):
            for route in ("DAY", "NIGHT", "ALL"):
                for state in ("CLOSED", "OPEN", "ALL"):
                    group = [v for v in rows if r in ("R", part(v.d)) and route in ("ALL", v.route)
                             and state in ("ALL", status[v.i, v.d])]
                    net, fee, k = (fsum(getattr(v, col) for v in group) for col in ("net", "fee", "k"))
                    x = fsum(v.x for v in days if r in ("R", part(v.d)) and route in ("ALL", v.route)
                             and state in ("ALL", status[v.i, v.buy]))
                    out["amount"].append((p, r, route, state, len(group), net, fee, k, x))
                    if route == state == "ALL":
                        sums[p, r] = x, k

    grouped = {p: index(trade.loc[trade.p == p], "i", "d") for p in P}
    base = grouped["T"]
    for p in P:
        if p == "T":
            continue
        contrib = []
        for i, d in sorted(base.keys() | grouped[p].keys(), key=lambda key: key[::-1]):
            t, b = base.get((i, d)), grouped[p].get((i, d))
            if not t or not b:
                kind = "T_ONLY" if t else "P_ONLY"
            elif t.route != b.route:
                kind = t.route + "_" + b.route
            else:
                require(t.entry == b.entry and (t.exit == b.exit or pd.isna(t.exit) and pd.isna(b.exit)),
                        "common campaign times")
                equal(t.net, b.net, "common campaign net")
                kind = "COMMON"
            if kind == "COMMON":
                v = (t.net * (int(b.removed) - int(t.removed)), 0., 0.)
            else:
                v = (0., t.k if t else 0., b.k if b else 0.)
            contrib.append((part(d), *v))
            out["match"].append((p, i, d, kind, t.removed if t else None, b.removed if b else None, *v))
        for r in ("R", *PARTS):
            x, k = sums["T", r]
            a, b = sums[p, r]
            terms = [fsum(v[n] for v in contrib if r in ("R", v[0])) for n in (1, 2, 3)]
            equal(k - b, fsum((terms[0], terms[1], -terms[2])), "K attribution")
            out["delta"].append((p, r, x-a, k-b, *terms))
