"""One diagnostic pass, separate from the paired family benchmark."""
import argparse
from datetime import datetime, timezone
import json
from time import perf_counter

from benchmark import ROLES, exact, load, source_hashes


def measure(log, name, fn, *args):
    start = perf_counter()
    result = fn(*args)
    log[name] = perf_counter() - start
    return result


def s5(mod, state, log):
    r = mod.ref
    signals, plans, context, _ = measure(log, "collect", r.collect, state.panel)
    if measure(log, "recover", r.recover, context, plans) != signals:
        raise AssertionError("decision reconstruction")
    for name in ("C", "M"):
        path, orders = measure(log, name + ".execute", r.execute, state.market, state.role,
                               name, signals, state.nights, state.openings)
        tables, _ = measure(log, name + ".calculate", r.calculate, state.market, state.role, path, orders)
        trades = tables["trades"]
        cash = measure(log, name + ".cash", r.rows, trades)
        measure(log, name + ".audit", r.audit, trades, cash)
        claims = measure(log, name + ".reserve", r.reserve.attach, orders, trades)
        measure(log, name + ".check", r.reserve.check, claims, trades)
        yield name, dict(requests=len(orders), trades=len(trades))


def s6(mod, state, log):
    cb, _ = state
    ctx, lib, market = cb.cache.contexts, cb.lib, cb.market
    features = measure(log, "generate", mod.ref.generate, cb.role, ctx, market["dni"])
    if cb.role == "independent":
        clocks = measure(log, "clocks", lambda: {p: mod.SparseClock(c["bars"]) for p, c in ctx.items()})
    for name in ("A", "ALL"):
        events = measure(log, name + ".route", mod.ref.route, features, name)
        result = measure(log, name + ".execute", mod.ref.execute, cb.role, ctx, events)
        if cb.role == "independent":
            reduced = measure(log, name + ".sparse", mod.independent, clocks, events)
            exact(result, reduced, name)
        tables = measure(log, name + ".assemble", lib.assemble, market, result[0])
        measure(log, name + ".evidence", mod.proof, lib, market)
        yield name, dict(events=len(events), trades=len(tables["trades"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strategy", choices=["S5", "S6"])
    args = parser.parse_args()
    mod = load(args.strategy)
    for role in ROLES:
        state = mod.fixture(role, "matrix")
        log = {}
        analyze = s5 if args.strategy == "S5" else s6
        counts = dict(analyze(mod, state, log))
        print(json.dumps(dict(strategy=args.strategy, role=role, seconds=log, counts=counts,
                              sources=source_hashes(mod), finished=datetime.now(timezone.utc).isoformat())),
              flush=True)


if __name__ == "__main__":
    main()
