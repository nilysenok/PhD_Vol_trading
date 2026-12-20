"""Independent artificial S5-01 role and scalar oracle projection."""

from copy import deepcopy
from fractions import Fraction

from author05_engine import Engine, Panel, PAPERS
from author05_finance import aggregate, linear_trade, max_t, strata, support_status, tail_reduced
from author05_fixtures import D, Q, X, FIXTURES, inputs, stamp


def run_case(data, *, stress_price=0, stress_time=0, stop=None):
    engine = Engine(Panel(data), stress_price, stress_time)
    out = engine.run(stop)
    return aggregate(engine) if stop is None else out


def _buying(out):
    return sorted({row["book"] for row in out["ledger"]
                   if row["paper"] == X and row["date"] == D and row["direction"] == "BUY"})


def _campaign(out, book, paper=X):
    return next(row for row in out["campaigns"] if row["book"] == book and row["paper"] == paper)


def _row(j, paper, day, net, entry):
    return dict(id=f"j{j}", paper=paper, date=day, entry=entry, net=net)


def _tail_cases():
    daily0 = [dict(paper=X, date=D, net=7)]
    w00 = tail_reduced([], daily0)
    w20 = [_row(j, PAPERS[(j - 1) % 10], D if j <= 10 else Q,
                Fraction(j, 10), 1 if j <= 10 else 2) for j in range(1, 21)]
    daily20 = [dict(row) for row in w20]
    daily20[-1]["net"] += Fraction("1.25")
    w50 = [_row(j, PAPERS[(j - 1) % 17], 15 + (j - 1) // 17,
                Fraction(3) if j in (1, 2, 18) else Fraction(j, 100), (j - 1) // 17)
           for j in range(1, 51)]
    wo = [_row(1, X, Q, 4, 1)]
    daily_open = [dict(paper=X, date=D, net=1), dict(paper=X, date=Q, net=3)]
    both = w50.copy()
    both[1] = dict(both[1], paper=X)
    daily_both = [dict(row) for row in both if row["id"] != "j2"]
    daily_both[0]["net"] += both[1]["net"]
    return {
        "W00": w00,
        "W20": tail_reduced(w20, daily20),
        "W50": tail_reduced(w50, w50),
        "WO": tail_reduced(wo, daily_open),
        "WO_sum": tail_reduced(both, daily_both),
    }


def _invalid_inputs():
    def invalid(name, edit):
        data = inputs("F01")
        row = next(bar for bar in data["bars"]
                   if (bar["date"], bar["paper"], bar["slot"]) == (D, X, 4))
        edit(data, row)
        try:
            Panel(data)
        except ValueError:
            return name, True
        return name, False

    return dict([
        invalid("duplicate", lambda data, row: data["bars"].append(dict(row))),
        invalid("bad_low", lambda data, row: row.update(L="120")),
        invalid("zero_price", lambda data, row: row.update(C="0")),
        invalid("off_tick", lambda data, row: row.update(C="100.001")),
        invalid("missing_unit", lambda data, row: data["units"][0].update(effective_ts=10**10)),
        invalid("derived_previous", lambda data, row: data["previous_session"][0].update(C="101")),
        invalid("phase", lambda data, row: data["calendar"][0].update(phase=("buy", "close"))),
        invalid("capital", lambda data, row: data["limits"][0].update(cash="-1")),
        invalid("entry_mode", lambda data, row: data["cases"][0].update(type="OTHER")),
        invalid("provenance", lambda data, row: data["cases"][0].update(provenance="historical")),
    ])


def prefix_equal(data, moment, mutation="price"):
    """Compare already-observable signals and requests after a future mutation."""
    mutated = deepcopy(data)
    stamp_at = moment[0] if isinstance(moment, tuple) else moment
    phase = moment[1] if isinstance(moment, tuple) else 5
    parents = {(r["previous_date"], r["paper"]) for r in mutated["previous_session"]}
    future = next((bar for bar in reversed(mutated["bars"])
                   if bar["close_available_ts"] > stamp_at and bar["open_ts"] > stamp_at
                   and (bar["date"], bar["paper"]) not in parents), None)
    if mutation == "price" and future is not None:
        future.update(C="147", H="147")
    elif mutation == "delete" and future is not None:
        mutated["bars"].remove(future)
    elif mutation == "delay" and future is not None:
        future["close_available_ts"] += 1
    elif mutation == "dividend":
        mutated["dividends"].append(dict(date=Q, paper=X, available_ts=stamp_at + 1,
                                         amount="1", entitled=True))
    elif mutation == "restore":
        used = {(bar["date"], bar["paper"], bar["slot"]) for bar in mutated["bars"]}
        missing = next((row for row in mutated["calendar"]
                        if (row["open_ts"], 3) > (stamp_at, phase)
                        and (row["date"], X) not in parents
                        and (row["date"], X, row["slot"]) not in used), None)
        if missing is None:
            raise ValueError("no transformable missing future bar")
        mutated["bars"].append(dict(
            date=missing["date"], paper=X, slot=missing["slot"], open_ts=missing["open_ts"],
            close_available_ts=missing["close_ts"], O="107", H="107", L="107", C="107",
            multiplicity=1,
        ))
    else:
        mutated["permissions"].append(dict(paper=X, open_ts=stamp_at + 600,
                                           available_ts=stamp_at + 1, allowed=False, reason="FUTURE"))
    baseline, alternate = run_case(data, stop=moment), run_case(mutated, stop=moment)
    return all(baseline[key] == alternate[key] for key in ("events", "decisions", "orders", "ledger"))


def prefix_sweep(cases=FIXTURES):
    """Stream phase-prefix checks across the complete artificial session grid."""
    for case in cases:
        data = inputs(case)
        row = data["cases"][0]
        observation_times = {bar["close_available_ts"] for bar in data["bars"]}
        observation_times.update(slot["open_ts"] for slot in data["calendar"])
        observation_times.update(e["decision_available_ts"] for e in data["evening"])
        for moment in sorted(observation_times):
            if row["rights_start"] <= moment <= row["right_edge"]:
                for phase in (1, 2, 3, 4):
                    yield case, moment, phase, prefix_equal(data, (moment, phase))


def oracle_results():
    """Compute canonical X01 buying books and separate financial checks."""
    outs = {case: run_case(inputs(case)) for case in (*FIXTURES, "F06exclude", "F07tlate", "F10early")}
    result = {case: _buying(out) for case, out in outs.items()}
    for key, (selected, reduced) in _tail_cases().items():
        result[key] = [row["id"] for row in selected]
        result[key + "_net"] = float(sum(row["net"] for row in reduced))
    result["W20_X10_day2_net"] = float(_tail_cases()["W20"][1][-1]["net"])
    result["WO_day1_net"], result["WO_day2_net"] = [
        float(row["net"]) for row in _tail_cases()["WO"][1]
    ]

    for case, book in (("F01", "AI"), ("F01", "A"), ("F04", "B"),
                       ("F08e", "A"), ("F09a", "A"), ("F09b", "A"), ("F09c", "A")):
        row = _campaign(outs[case], book)
        for key in ("gross", "fees", "net"):
            result[f"{case}_{book}_{key}"] = float(row[key])
        result[f"{case}_{book}_status"] = list(row["status"])
    for suffix, params in (("", {}), ("_no_right", {"entitled": False})):
        row = linear_trade(100, 104, dividend=1, rate="0.50", **params)
        for k, v in row.items():
            result[f"F12_{k}{suffix}"] = float(v)
    stress = run_case(inputs("F01"), stress_price="0.0005")
    result["stress_price_F01_AI_net"] = float(_campaign(stress, "AI")["net"])
    stress = run_case(inputs("F01"), stress_time=1)
    result["stress_time_F01_AI_net"] = float(_campaign(stress, "AI")["net"])
    result.update({f"invalid_{name}": val for name, val in _invalid_inputs().items()})
    result["F11_prefix"] = all(prefix_equal(inputs(k), stamp(6)) for k in FIXTURES)
    for mutation in ("price", "delete", "delay", "dividend", "permission", "restore"):
        case = "F09a" if mutation == "restore" else "F01"
        result[f"F11_future_{mutation}"] = prefix_equal(inputs(case), stamp(6), mutation)
    result["F07t_equal_phase"] = _phase_permutation()
    result["F06_own_excluded"] = _market_own_invariance(outs)
    result["money_reconciles"] = all(
        r["daily_reconciles"] and r["w5_reconciles"] and r["no_overdraw"]
        for out in outs.values() for r in out["checks"]
    )
    for n, names in ((19, 5), (20, 4), (20, 5)):
        support = [[(i, PAPERS[i % names]) for i in range(n)]] * 2
        result[f"support_{n}_{names}"] = support_status(support, 1, 0)
    for depth in (25, 50, 100, "100.01"):
        result[f"stratum_{depth}"] = strata(depth)
    result["maxT_positive_example"] = list(map(float, max_t([[[1], [1], [1]]] * 7)))
    return result


def _phase_permutation():
    data = inputs("F07t")
    first = run_case(data)
    data["bars"].reverse()
    second = run_case(data)
    return first == second


def _market_own_invariance(outs):
    def events(case):
        return [(e["status"], e["value"], e["level"], e["publication"])
                for e in outs[case]["events"] if e["book"] == "C" and e["paper"] == X]

    return bool(events("F06")) and events("F06") == events("F06exclude")
