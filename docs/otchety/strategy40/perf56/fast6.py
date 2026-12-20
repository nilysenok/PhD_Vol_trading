"""S6-05 candidate books. Keep the two original rational solvers and execution engines."""
from copy import copy
from importlib import import_module
import json

import numpy as np
import pandas as pd

from parallel56 import dispatch
import source_s605 as ref
from fixture_s605 import generated, MODES
from source01 import DECISIONS, LEDGER, ORDERS, simulate
from c110_independent_clock import next_weekday

BOOKS = tuple(ref.BRANCHES)


def fixture(role, mode):
    ref.require(role in ("author", "independent") and mode in MODES, "scope")
    views, desc, _ = generated(mode)
    cb = ref.Callbacks(role, views, desc)
    controls = {}
    for name in ("CTRL", "REF"):
        result = cb.call(name)
        scores = cb.lib.score_result(result, "S6")
        controls[name] = {view: dict(metrics=scores[view]) for view in result["views"]}
        if name == "REF":
            controls[name]["primary"]["tables"] = result["views"]["primary"]["tables"]
    return cb, controls


def contexts(cache):
    # The native source also holds auxiliary dataframes that these books never read.
    return {p: {"bars": v["bars"]} for p, v in cache.contexts.items()}


def library(role):
    return import_module("c118_" + ("independent_" if role == "independent" else "") + "pipeline")


def proof(lib, market):
    source = {p: b[list(lib.SOURCE_FIELDS)] for p, b in sorted(market["bary"].items())}
    return dict(input_arrays=lib.input_proof(market), input_bar_inventory=lib.input_inventory(market),
                source_digest=lib.digest(source))


def finish(lib, market, name, events, executed, inputs):
    positions, evidence = executed
    # The parent supplies the identical feature tables once, preserving key order.
    tables = {**lib.assemble(market, positions), "opportunities": None, "prefix": None,
              "events": events, **evidence}
    ref.require(list(events) == ref.EVENTS, "event schema")
    tables["source_calendar"] = pd.DataFrame(dict(date=market["dni"]))
    metadata = dict(policy_id="S6-05:" + name, offset=0, policy_years=list(ref.YEARS),
                    **inputs, feature_version="S6-05:v1")
    view = dict(tables=tables, market=market, metadata=metadata)
    lib.rate_evidence(view)
    metrics = lib.score_result({"views": {"primary": view}}, "S6")
    return tables, metrics["primary"], metadata


def baseline(state):
    cb = copy(state[0])
    cb.used = cb.used.copy()
    outputs = {}
    for name in BOOKS:
        result = cb.call(name)
        view = result["views"]["primary"]
        score = cb.lib.score_result(result, "S6")["primary"]
        outputs[name] = view["tables"], score, view["metadata"]
    return outputs


def criteria(state, outputs, mode):
    from c104_artifacts import canonical
    from screen_s605 import analyze
    from gates_s605 import decide

    cb, controls = state
    books = {**controls, **{k: {"primary": dict(tables=t, metrics=m)}
                            for k, (t, m, _) in outputs.items()}}
    # Native review sees scalar types after the JSON manifest round trip.
    views = {k: {v: dict(row, metrics=json.loads(canonical(row["metrics"])))
                 for v, row in group.items()} for k, group in books.items()}
    derived, stats = analyze(views, cb.role)
    decision = decide(views, derived["support"], stats["rows"], cb.role, stats["match"], stats["absolute"])
    return dict(decision=decision, support=len(derived["support"]), rows=len(stats["rows"]),
                matches=len(stats["match"]))


class SparseClock:
    """Independent S6 only. One 17:50 decision per date, entry at the first
    18:20–18:59 open, exit at the first open at or past the next weekday 10:10.
    simulate still decides whether any of these transitions actually happen.
    """
    def __init__(self, bars):
        times = pd.DatetimeIndex(bars.vremya)
        ref.require(len(times) and times.is_unique and times.is_monotonic_increasing
                    and not times.hasnans and times.tz is None, "clock")
        self.size = len(times)
        self.horizon = times[-1] + ref.STEP
        minutes = times.hour * 60 + times.minute
        ix = np.flatnonzero((minutes >= 1100) & (minutes < 1140))
        days = times[ix].normalize()
        first = ix[~days.duplicated()]
        caps = [next_weekday(d, minute=610) for d in days.unique()]
        exits = times.searchsorted(pd.DatetimeIndex(caps))
        self.kept = np.union1d(first, exits[exits < len(times)])
        self.raw = bars.iloc[self.kept].reset_index(drop=True)
        self.lengths = np.diff(np.r_[0, self.kept, self.size])

    def execute(self, events, symbol):
        if len(events):
            ref.require(events.strategy.eq("S6").all() and events.ticker.eq(symbol).all()
                        and events.signal_date.is_unique and events.signal_date.is_monotonic_increasing
                        and events.signal_time.eq(events.signal_date + pd.Timedelta(minutes=1070)).all()
                        and events.signal_date.dt.normalize().equals(events.signal_date)
                        and events.signal_time.max() <= self.horizon, "S6-05 decision clock")
        pos, decisions, ledger, orders = simulate(self.raw, events, symbol, self.horizon)
        # Decision bar is already the original signal index. Remap only open indices.
        if len(ledger):
            ledger["bar"] = self.kept[ledger.bar.to_numpy()]
        if len(orders):
            actual = orders.open_bar >= 0
            orders.loc[actual, "open_bar"] = self.kept[orders.open_bar[actual].to_numpy()]
        return np.repeat(np.r_[0., pos], self.lengths), decisions, ledger, orders


def independent(clocks, events):
    positions, parts = {}, [[], [], []]
    for symbol in ref.SYMBOLS:
        part = events.loc[events.ticker == symbol]
        positions[symbol], *logs = clocks[symbol].execute(part, symbol)
        for group, table in zip(parts, logs):
            if len(table):
                group.append(table)
    tables = {name: pd.concat(group, ignore_index=True) if group else pd.DataFrame(columns=cols)
              for name, group, cols in zip(("decisions", "ledger", "orders"), parts,
                                           (DECISIONS, LEDGER, ORDERS))}
    tables["decisions"]["selected"] = tables["decisions"].selected.astype(bool)
    return positions, tables


class Worker:
    def __init__(self, role, market, ctx):
        self.role, self.market = role, market
        self.ctx = ctx
        self.lib = library(role)
        self.clocks = None

    def paper(self, task):
        symbol, dates = task
        return list(ref.paper(symbol, self.ctx[symbol]["bars"], dates, self.role))

    def book(self, task):
        name, events = task
        if self.role == "independent":
            if self.clocks is None:
                self.clocks = {k: SparseClock(c["bars"]) for k, c in self.ctx.items()}
            result = independent(self.clocks, events)
        else:
            result = ref.execute(self.role, self.ctx, events)
        return finish(self.lib, self.market, name, events, result, proof(self.lib, self.market))


def generate(run, market):
    ref.require(set(market["bary"]) == set(ref.SYMBOLS), "universe")
    dates = pd.DatetimeIndex(market["dni"])
    ref.require(not dates.hasnans and dates.tz is None and dates.is_unique and dates.is_monotonic_increasing
                and dates.normalize().equals(dates) and dates.max() < ref.STOP, "calendar")
    dates = dates[(dates >= ref.START) & (dates.dayofweek < 5)]
    jobs = ((symbol, dates) for symbol in ref.SYMBOLS)
    rows, trace = zip(*(item for group in run("paper", jobs) for item in group))
    features = pd.DataFrame(rows, columns=ref.FIELDS).astype({k: float for k in ("F", "U", "J", "LJ")})
    ref.require(len(features) == 17 * len(dates) > 0 and features.source_id.is_unique, "coverage")
    return dict(opportunities=features, prefix=pd.DataFrame(trace, columns=["source_id", "slots", "defects", "trace"]))


def optimized(state, workers):
    cb, _ = state
    ref.require(cb.used == ["CTRL", "REF"] and cb.features is None, "fresh reference required")
    market = cb.market
    ctx = contexts(cb.cache)
    ref.require(set(ctx) == set(ref.SYMBOLS), "contexts")
    with dispatch(workers, Worker, cb.role, market, ctx) as run:
        features = generate(run, market)
        jobs = ((name, ref.route(features, name)) for name in BOOKS)
        outputs = dict(zip(BOOKS, run("book", jobs)))
    for tables, _, _ in outputs.values():
        tables.update(features)
    return outputs
