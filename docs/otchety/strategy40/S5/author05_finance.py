"""Exact financial aggregation, campaign tail removal and synthetic diagnostics."""

from collections import defaultdict
from fractions import Fraction
from itertools import product

from author05_engine import BOOKS, FEE, PAPERS, money


def linear_trade(buy, sell, *, q=1, dividend=0, rate=0, entitled=True):
    buy, sell, q, rate = map(money, (buy, sell, q, rate))
    payout = q * money(dividend) if entitled else Fraction(0)
    gross = q * (sell - buy)
    fee = FEE * q * (buy + sell)
    net = gross + payout - fee
    return dict(gross=gross, fee=fee, dividend=payout, net=net, X=net - rate)


def tail_reduced(campaigns, days):
    """Deduct whole campaign net on its exit or latest observed date."""
    ordered = sorted(campaigns, key=lambda row: (-money(row["net"]), row["entry"], row["paper"]))
    count = len(ordered)
    take = min(count, max(1, round(Fraction(count, 20)))) if count else 0
    selected = ordered[:take]
    deductions = defaultdict(Fraction)
    for row in selected:
        deductions[row["date"], row["paper"]] += money(row["net"])
    reduced = [
        dict(row, net=money(row["net"]) - deductions.pop((row["date"], row["paper"]), 0))
        for row in days
    ]
    if deductions:
        raise ValueError("campaign exit or marking date missing from daily money")
    return [dict(row) for row in selected], reduced


def aggregate(engine):
    """Mark each day's cash and holdings; reconcile the change in equity."""
    panel, out = engine.panel, engine.out
    operations = defaultdict(list)
    for row in out["ledger"]:
        operations[row["book"], row["paper"], row["date"]].append(row)
    marks = {}
    cutoff = panel.case["right_edge"]
    for day, paper, slot in sorted(panel.bars):
        row = panel.bars[day, paper, slot]
        if row["close_available_ts"] <= cutoff:
            marks[day, paper] = row["C"] * row["cash_factor"]
    days = sorted(day for day, slot in panel.calendar
                  if slot == 1 and panel.calendar[day, slot]["allowed"]
                  and panel.calendar[day, slot]["open_ts"] <= cutoff)
    for book, paper in product(BOOKS, PAPERS):
        cash = money(panel.limits[paper,]["cash"])
        last_equity = cash
        q = Fraction(0)
        mark = None
        for day in days:
            turnover, fee, dividend = Fraction(0), Fraction(0), Fraction(0)
            for row in operations[book, paper, day]:
                cash = row["cash"]
                fee += row["fee"]
                dividend += row["dividend"]
                side = row["direction"]
                if side == "BUY":
                    q += row["q"]
                elif side == "SELL":
                    q -= row["q"]
                if side in ("BUY", "SELL"):
                    turnover += abs(row["gross"])
                    mark = row["price"]
            mark = marks.get((day, paper), mark)
            equity = cash + q * (mark if mark is not None else 0)
            net = equity - last_equity
            last_equity = equity
            rf = panel.rates.get((day,))
            rate = money(rf["amount"]) if rf and rf["available_ts"] <= cutoff else Fraction(0)
            engine.record("daily_money", book, paper, day, None, None, 6, net=net, X=net - rate,
                          cash=cash, q=q, mark=mark, fee=fee, dividend=dividend,
                          rate=rate, turnover=turnover, equity=equity)
    for book in BOOKS:
        campaigns = [row for row in out["campaigns"] if row["book"] == book]
        original = [row for row in out["daily_money"] if row["book"] == book]
        selected, reduced = tail_reduced(campaigns, original)
        out["w5_selected"].extend(selected)
        out["w5_reduced_days"].extend(reduced)
        deducted = sum((row["net"] for row in selected), Fraction(0))
        difference = sum((row["net"] for row in original), Fraction(0)) - sum(
            (row["net"] for row in reduced), Fraction(0)
        )
        campaign_net = sum((row["net"] for row in campaigns), Fraction(0))
        daily_net = sum((row["net"] for row in original), Fraction(0))
        nonnegative = all(row["cash"] >= row["reserved"] >= 0
                          for row in out["positions"] if row["book"] == book)
        out["checks"].append(dict(
            case=panel.case["case"], variant=panel.case["variant"], book=book,
            w5_reconciles=difference == deducted, daily_reconciles=daily_net == campaign_net,
            no_overdraw=nonnegative,
        ))
    return out


def support_status(observations, first_effect, second_effect):
    """Count distinct supported dates and papers separately in each half."""
    for half in observations:
        if len({date for date, paper in half}) < 20 or len({paper for date, paper in half}) < 5:
            return "INSUFFICIENT"
    return "CONTINUES_DIAGNOSTIC" if min(first_effect, second_effect) > 0 else "REJECT"


def strata(depth_bp):
    d = money(depth_bp)
    if d <= 0:
        return None
    return next((end for end in (25, 50, 100) if d <= end), ">100")


def max_t(yearly, early_years=4):
    """Exact common year-block signs for equally sized yearly daily tables."""
    years = tuple(tuple(tuple(money(d) for d in series) for series in year) for year in yearly)
    if len(years) != 7 or any(len(year) != 3 for year in years):
        raise ValueError("expected seven yearly blocks and three primary contrasts")
    summaries = tuple(tuple((sum(series), len(series)) for series in year) for year in years)

    def evaluate(signs):
        values = []
        for j in range(3):
            halves = []
            for block in (range(early_years), range(early_years, len(years))):
                size = sum(summaries[i][j][1] for i in block)
                if not size:
                    raise ValueError("empty half")
                halves.append(sum(signs[i] * summaries[i][j][0] for i in block) / size)
            values.append(min(halves))
        return values

    observed = evaluate((1,) * 7)
    null = [max(evaluate(signs)) for signs in product((-1, 1), repeat=7)]
    return [Fraction(sum(x >= value for x in null), len(null)) for value in observed]
