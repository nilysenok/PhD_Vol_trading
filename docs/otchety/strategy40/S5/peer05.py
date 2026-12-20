"""Public independent S5 synthetic peer and computed oracle projections."""

from copy import deepcopy
from fractions import Fraction

from peer05_engine import BOOKS, InputError, evaluate, linear_money, remove_best5
from peer05_fixtures import (DAY, TARGET, artificial_failures, engine_cases, finance_cases,
                             time_at)


def purchased(output, paper=TARGET, date=DAY):
    return sorted(book for book, view in output["books"].items()
                  if any(row["hand"] == "BUY" and row["paper"] == paper and row["date"] == date
                         for row in view["ledger"]))


def support(rows, min_days=20, min_papers=5):
    days = {date for date, paper in rows}
    papers = {paper for date, paper in rows}
    return dict(dates=len(days), papers=len(papers),
                sufficient=len(days) >= min_days and len(papers) >= min_papers)


def contrast(supports, deltas):
    if not all(row["sufficient"] for row in supports):
        return "INSUFFICIENT"
    return "REJECT" if any(delta <= 0 for delta in deltas) else "POSITIVE_SYNTHETIC"


def depth_bucket(basis_points):
    value = Fraction(basis_points)
    if value <= 0:
        return None
    return next((i for i, end in enumerate((25, 50, 100), 1) if value <= end), 4)


def _prefix(output, cutoff):
    events = [row for row in output["events"] if row["stamp"] is not None and row["stamp"] <= cutoff]
    books = {name: ([row for row in view["decisions"] if row["stamp"] <= cutoff],
                    [row for row in view["ledger"] if row["stamp"] <= cutoff])
             for name, view in output["books"].items()}
    return events, books


def prefix_invariant(data, cutoff, cached=None):
    before = evaluate(data) if cached is None else cached
    changed = deepcopy(data)
    future_opens, future_closes = [], []
    for row in changed["bars"]:
        if row["close_available_ts"] > cutoff:
            row["close"] = str(Fraction(row["close"]) + 1)
            row["high"] = str(max(Fraction(row["high"]), Fraction(row["close"])))
            future_closes.append(row)
        opens = time_at(row["date"], row["slot"])
        if opens > cutoff:
            row["open"] = str(Fraction(row["open"]) + 1)
            row["high"] = str(max(Fraction(row["high"]), Fraction(row["open"])))
            future_opens.append(row)
    if future_closes:
        future_closes[-1]["close_available_ts"] += 1
    if future_opens:
        changed["bars"].remove(future_opens[-1])
        first = future_opens[0]
        stamp = time_at(first["date"], first["slot"])
        permission = dict(paper=first["paper"], open_ts=stamp, available_ts=stamp, allowed=False)
        if not any(all(row[k] == permission[k] for k in ("paper", "open_ts", "available_ts"))
                   for row in changed["permissions"]):
            changed["permissions"].append(permission)
        changed["dividends"].append(dict(date=first["date"], paper=first["paper"],
                                         available_ts=stamp, entitled=True, amount="1"))
    return _prefix(before, cutoff) == _prefix(evaluate(changed), cutoff)


def run_prefix_suite(cases, outputs):
    base = ("F01", "F02", "F03a", "F04", "F05", "F06", "F07s", "F08d", "F09a", "F10c")
    for name in base:
        data = cases[name]
        realized = outputs[name]
        stamps = {row["open_ts"] for row in data["calendar"] if row["date"] == DAY}
        stamps.update(row["close_available_ts"] for row in data["bars"] if row["date"] == DAY)
        stamps.update(row["decision_ts"] for row in data["evening"])
        for stamp in sorted(stamps):
            for cutoff in (stamp - 1, stamp):
                if not prefix_invariant(data, cutoff, realized):
                    return False
    return True


def _net(output, book):
    return sum(row["net"] for row in output["books"][book]["campaigns"] if row["paper"] == TARGET)


def _checked_failures():
    outcomes = {}
    for name, case in artificial_failures().items():
        try:
            evaluate(case)
        except InputError:
            outcomes[name] = "ERROR"
        else:
            outcomes[name] = "UNEXPECTED_SUCCESS"
    return outcomes


def oracle_results():
    """Compute case-level purchased book IDs and named diagnostics."""
    cases = engine_cases()
    outputs = {name: evaluate(data) for name, data in cases.items()}
    result = {name: purchased(output) for name, output in outputs.items()}
    result["F11"] = run_prefix_suite(cases, outputs)
    cash_case = linear_money(1, 100, 104, 1, "0.50")
    result["F12"] = {f"{key}_cash": float(value) for key, value in cash_case.items()}
    for name, (campaigns, days) in finance_cases().items():
        selected, reduced = remove_best5(campaigns, days)
        result[name] = dict(selected=[row["id"] for row in selected],
                            original_net_cash=float(sum(days.values())),
                            reduced_net_cash=float(sum(reduced.values())))
    result["F01_AI_net_cash"] = float(_net(outputs["F01"], "AI"))
    result["F01_A_net_cash"] = float(_net(outputs["F01"], "A"))
    result["F04_B_net_cash"] = float(_net(outputs["F04"], "B"))
    result["F09c_A_net_cash"] = float(_net(outputs["F09c"], "A"))
    result["invalid_inputs"] = _checked_failures()
    return result


__all__ = ["BOOKS", "InputError", "contrast", "depth_bucket", "evaluate", "oracle_results",
           "prefix_invariant", "purchased", "support"]
