"""S5-05 after REF118. One synthetic role at a time, no publication or history."""
from collections import Counter
from copy import copy
from dataclasses import replace
from operator import attrgetter

import numpy as np
import pandas as pd

from parallel56 import dispatch
from r05_adapter import END, PAPERS, TRADE, assemble, require
from r05_rate_fixture import candidate
from s505 import engine as ref
from s505.artificial import matrix
from s505.schema import DAY, NAMES

BOOKS = NAMES[1:]
values = attrgetter(*ref.COLUMNS)
numeric = attrgetter("u", "f", "pivot", "q", "initial", "v", "w", "z", "end", "local_depth", "low_v")


def fixture(role, mode):
    from capital05_panel import panel
    from r05_synthetic import fixture as small

    require(role in ("author", "independent") and mode in ("matrix", "positive", "cash"), "scope")
    seed = candidate()
    chosen = matrix() if mode == "matrix" else panel() if mode == "positive" else small("cash")
    views = assemble(replace(chosen, rate_base_nominal=seed.rate_base_nominal,
                             raw_calendar=seed.raw_calendar))
    state = ref.Engine(views, role)
    state.compute("REF118")
    # Only the four night tables and the evening calendar enter the next 25 books.
    state.ref = {k: state.ref[k] for k in ref.NIGHT}
    return state


def baseline(state):
    engine = copy(state)
    return {name: engine.compute(name) for name in BOOKS}


class Worker:
    def __init__(self, state):
        self.engine = copy(state)

    def scan(self, dates):
        panel = self.engine.panel
        evaluate = ref.author.scan if panel.role == "author" else ref.peer.scan
        counts, result = Counter(), []
        for day in dates:
            bars = panel.rows(day)
            binary = ref.binary_basis(panel, day, bars, counts)
            chosen = evaluate(bars, day)
            shadow = evaluate(binary, day, shadow=True) if bars else chosen
            for symbol in PAPERS:
                item, other = chosen[symbol], shadow[symbol]
                f, g = item.f, other.f
                delta = (item.windows != other.windows, f.t != g.t, f.phase != g.phase,
                         f.dips != g.dips, f.depth != g.depth, f.band != g.band,
                         numeric(f) != numeric(g))
                result.append((day, symbol, item, delta, other.x, other.y))
        return counts, result

    def book(self, task):
        name, active = task
        e = self.engine
        # execute() itself rejects t=0 from the per-ticker queue. Keep the full
        # opportunity tables in the parent and send only requests with a clock.
        e.signals, e.plans = active, {}
        if name != "E_REF":
            return e.compute(name)
        binary, orders = ref.execute(e.market, e.role, name, active, e.nights, e.openings)
        tables, score = ref.calculate(e.market, e.role, binary, orders)
        trades = tables["trades"]
        tables["cash"] = ref.rows(trades)
        balance = ref.audit(trades, tables["cash"])
        tables["requests"] = ref.reserve.attach(orders, trades)
        balance["full_short"] = ref.reserve.check(tables["requests"], trades)
        # Filled by the parent once, in the original order of the table keys.
        tables.update(context=None, units=None)
        for k in ref.NIGHT:
            tables[k] = e.ref[k].copy()
        tables["ledger"][["old_x", "x", "delta_x", "fee"]] *= ref.WEIGHT
        return tables, score, dict(book=name, lag=2, weight="2000/2001", cash=balance,
                                   windows=list(ref.SLOTS), due=[7, 45])


def collect(run, workers):
    dates = pd.bdate_range(TRADE, END).date
    # Ordered map keeps the original date/ticker order even on sparse years.
    counts, signals, context, masks = Counter(), {}, [], {}
    decisions = np.empty((len(dates) * len(PAPERS), len(DAY), 3), dtype=bool)
    for subtotal, rows in run("scan", np.array_split(dates, workers * 8)):
        counts.update(subtotal)
        for day, symbol, item, delta, x, y in rows:
            signals[day, symbol] = item
            key = item.x, item.y, x, y
            if key not in masks:
                masks[key] = np.asarray([
                    (k in item.x, k in item.y, (k in item.x, k in item.y) != (k in x, k in y))
                    for k in DAY], dtype=bool)
            decisions[len(context)] = masks[key]
            context.append((symbol, day.isoformat(), *values(item.f), *item.windows, *delta))
    require(len(context) == len(signals) == len(decisions), "decision coverage")
    frame = pd.DataFrame(context, columns=["ticker", "date", *ref.COLUMNS, *ref.WITNESS])
    keys = frame[["ticker", "date", "t"]]
    plans = {name: keys.assign(**dict(zip(ref.LABELS[3:], data.T)))
             for name, data in zip(DAY, decisions.swapaxes(0, 1))}
    units = pd.DataFrame([(p, counts[p, "bars"], counts[p, "unit_ulp"]) for p in PAPERS],
                         columns=["ticker", "bars", "unit_ulp"])
    require(ref.recover(frame, plans) == signals, "decision reconstruction")
    return {k: s for k, s in signals.items() if s.f.t}, plans, frame, units


def optimized(state, workers):
    require(state.signals is None and state.ref is not None, "fresh REF118 required")
    with dispatch(workers, Worker, state) as run:
        active, plans, context, units = collect(run, workers)
        outputs = dict(zip(BOOKS, run("book", ((name, active) for name in BOOKS))))
    for name in DAY:
        outputs[name][0]["opportunity"] = plans[name]
    outputs["E_REF"][0].update(context=context, units=units)
    return outputs


def criteria(state, outputs, mode):
    from s505 import proof
    from study.summary import metrics

    books, flags = {}, {}
    for name, (tables, score, _) in outputs.items():
        proof.add(books, name, tables)
        if mode == "matrix":
            row = metrics(score, dict(prosadka_pct=0., mera=0.))
            # Same as study05.measure: these two gates need an absent CTRL.
            row["gate_dd"] = row["gate_measure"] = None
            flags[name] = row
    return dict(coverage=proof.verify(books, mode), scores=flags)
