"""Independent, in-memory S5-01 evaluator for artificial tables only."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction


DAY_BOOKS = ("AI", "AD", "A", "BP", "B", "CM", "CQ", "C")
BOOKS = DAY_BOOKS + tuple(f"E_{name}" for name in DAY_BOOKS) + ("E_REF",)
FEE = Fraction("0.0005")


class InputError(ValueError):
    """The synthetic adapter rejected the supplied contract."""


def keyed(rows, *columns):
    result = {}
    for row in rows:
        key = tuple(row[column] for column in columns)
        if key in result:
            raise InputError(f"duplicate {columns}: {key}")
        result[key] = row
    return result


def normalized(data):
    cases = data.get("cases", [])
    if len(cases) != 1 or cases[0].get("provenance") != "synthetic":
        raise InputError("synthetic provenance required")
    calendar = keyed(data["calendar"], "date", "slot")
    dates = sorted({date for date, _ in calendar})
    for date in dates:
        rows = [calendar[d, slot] for d, slot in sorted(calendar) if d == date]
        if (len(rows) > 16 or [r["slot"] for r in rows] != list(range(1, len(rows) + 1))
                or any(r["close_before_open"] is not True
                       or r["close_ts"] != r["open_ts"] + 600 for r in rows)
                or any(a["close_ts"] != b["open_ts"] for a, b in zip(rows, rows[1:]))):
            raise InputError("calendar phases or slots")
    limits = keyed(data["limits"], "paper")
    if len(limits) != 17 or len(dates) > 4:
        raise InputError("artificial size limits")
    papers = tuple(sorted(paper for paper, in limits))
    for row in limits.values():
        cash, reserve, q, reserved = map(Fraction, (row["cash"], row["reserve"],
                                                    row["q"], row["initial_reserved"]))
        if min(cash, reserve, reserved) < 0 or q <= 0 or reserved > cash:
            raise InputError("cash contract")
    unit_rows = keyed(data["units"], "paper", "effective_ts")
    units = defaultdict(list)
    for (paper, when), row in sorted(unit_rows.items()):
        factors = tuple(Fraction(row[k]) for k in ("price_factor", "cash_factor", "tick"))
        if paper not in papers or min(factors) <= 0:
            raise InputError("invalid units")
        units[paper].append((when, *factors))
    if set(units) != set(papers):
        raise InputError("missing units")
    raw = keyed(data["bars"], "date", "paper", "slot")
    bars = {}
    for (date, paper, slot), row in raw.items():
        calendar_row = calendar.get((date, slot))
        if calendar_row is None or paper not in papers or row["multiplicity"] != 1:
            raise InputError("bar outside calendar")
        stamp = calendar_row["open_ts"]
        active = [unit for unit in units[paper] if unit[0] <= stamp]
        if not active or row["close_available_ts"] < calendar_row["close_ts"]:
            raise InputError("units or availability")
        _, factor, cash_factor, tick = active[-1]
        opening, high, low, close = (Fraction(row[k]) for k in ("open", "high", "low", "close"))
        if (low <= 0 or min(opening, close) < low or max(opening, close) > high
                or any(value % tick for value in (opening, high, low, close))):
            raise InputError("invalid OHLC or tick")
        bars[date, paper, slot] = dict(open=opening * factor, high=high * factor,
                                      low=low * factor, close=close * factor, stamp=stamp,
                                      available=row["close_available_ts"], cash_factor=cash_factor)
    previous = {}
    for (date, paper), row in keyed(data["previous_session"], "date", "paper").items():
        prev = row["previous"]
        slots = [slot for d, slot in sorted(calendar) if d == prev]
        records = [bars.get((prev, paper, slot)) for slot in slots]
        complete = bool(records) and all(records)
        if bool(row["complete"]) != complete:
            raise InputError("previous-session completeness")
        if complete:
            h, l, c = (max(b["high"] for b in records), min(b["low"] for b in records),
                       records[-1]["close"])
            pivot = (h + l + c) / 3
            if (h, l, c, pivot) != tuple(Fraction(row[k]) for k in ("high", "low", "close", "pivot")):
                raise InputError("previous-session derived values")
            previous[date, paper] = (pivot, l, c)
    permissions = keyed(data["permissions"], "paper", "open_ts", "available_ts")
    if any(not isinstance(row["allowed"], bool) for row in permissions.values()):
        raise InputError("permission type")
    return cases[0], calendar, bars, previous, limits, papers, permissions


def ready_prefix(sequence, end, as_of):
    return all(bar is not None and bar["available"] <= as_of for bar in sequence[:end])


def first_local(sequence):
    if any(bar is None for bar in sequence[:3]):
        return None, "MISSING_RANGE"
    boundary = max(bar["high"] for bar in sequence[:3])
    for slot in range(4, 11):
        current = sequence[slot - 1]
        if current is None or not ready_prefix(sequence, slot, current["available"]):
            return None, "MISSING_PREFIX"
        if current["close"] > boundary:
            return (slot, current["available"], boundary), "PROBE"
    return None, "NO_LOCAL_BREAK"


def first_pivot(sequence, context):
    if context is None:
        return None, "MISSING_PREVIOUS_SESSION"
    pivot, lower, _ = context
    for slot in range(4, 11):
        current = sequence[slot - 1]
        if current is None or not ready_prefix(sequence, slot, current["available"]):
            return None, "MISSING_PREFIX"
        if sequence[slot - 2]["close"] <= pivot < current["close"]:
            failed = any(bar["close"] < lower for bar in sequence[:slot - 1])
            return (slot, current["available"], pivot, failed), "PROBE"
    return None, "NO_PIVOT_BREAK"


def market_snapshot(date, paper, slot, stamp, papers, bars, previous):
    peers = [other for other in papers if other != paper]
    if any((date, other) not in previous for other in peers):
        return None
    curve, availability = [], []
    for k in range(1, slot + 1):
        observations = [bars.get((date, other, k)) for other in peers]
        if any(bar is None or bar["available"] > stamp for bar in observations):
            return None
        values = (bar["close"] / previous[date, other][2]
                  for other, bar in zip(peers, observations))
        curve.append(sum(values) / len(peers))
        availability.append(max(bar["available"] for bar in observations))
    upper = max(curve[:3])
    first = next((k for k in range(3, slot) if curve[k] > upper), None)
    if curve[-1] <= upper:
        return curve[-1], upper, "NO_MARKET_BREAK"
    # The first crossing is only known once the necessary earlier prefix is public.
    first_availability = max(availability[:first + 1])
    label = "EARLIER" if first_availability < stamp else "SIMULTANEOUS"
    return curve[-1], upper, label


def create_signals(case, calendar, bars, previous, papers):
    events, signals = [], []
    for date in case["trade_dates"]:
        n = sum(day == date for day, _ in calendar)
        for paper in papers:
            def record(book, outcome, slot=None, stamp=None, level=None, **extra):
                event = dict(date=date, paper=paper, book=book, outcome=outcome,
                             slot=slot, stamp=stamp, level=level, **extra)
                events.append(event)
                if outcome == "ELIGIBLE":
                    signals.append(dict(event, entry_slot=slot + 1))
            if n < 13:
                for book in DAY_BOOKS:
                    record(book, "SHORT_SESSION")
                continue
            sequence = [bars.get((date, paper, slot)) for slot in range(1, 11)]
            local, reason = first_local(sequence)
            if local:
                t, stamp, boundary = local
                record("AI", "ELIGIBLE", t, stamp, boundary)
                check = sequence[t] if t < 10 else None
                if check and ready_prefix(sequence, t + 1, check["available"]):
                    record("AD", "ELIGIBLE", t + 1, check["available"], boundary)
                    record("A", "ELIGIBLE" if check["low"] > boundary else "NO_HOLD",
                           t + 1, check["available"], boundary)
                else:
                    status = "WINDOW_CLOSED" if t == 10 else "MISSING_CONFIRMATION"
                    record("AD", status, t, stamp, boundary)
                    record("A", status, t, stamp, boundary)
                market = market_snapshot(date, paper, t, stamp, papers, bars, previous)
                if market is None:
                    for book in ("CM", "CQ", "C"):
                        record(book, "MISSING_MARKET", t, stamp, boundary)
                else:
                    current, upper, label = market
                    for book, allows in (("CM", True), ("CQ", current > upper),
                                         ("C", label == "EARLIER")):
                        record(book, "ELIGIBLE" if allows else label, t, stamp, boundary,
                               market=current, market_upper=upper, market_order=label)
            else:
                for book in ("AI", "AD", "A", "CM", "CQ", "C"):
                    record(book, reason)
            pivot_check, reason = first_pivot(sequence, previous.get((date, paper)))
            if pivot_check:
                t, stamp, level, failed = pivot_check
                record("BP", "ELIGIBLE", t, stamp, level)
                record("B", "ELIGIBLE" if failed else "NO_PRECEDING_FAILURE", t, stamp, level)
            else:
                for book in ("BP", "B"):
                    record(book, reason)
    return events, signals


@dataclass
class Account:
    cash: Fraction
    q: Fraction
    reserve_limit: Fraction
    initial_reserved: Fraction
    pending: dict | None = None
    position: dict | None = None


def linear_money(quantity, entry, exit_, dividend=0, rate=0):
    q, entry, exit_, dividend, rate = map(Fraction, (quantity, entry, exit_, dividend, rate))
    fee = q * (entry + exit_) * FEE
    gross = q * (exit_ - entry)
    net = gross + dividend - fee
    return dict(gross=gross, fee=fee, net=net, X=net - rate)


def remove_best5(campaigns, days):
    sorted_campaigns = sorted(campaigns, key=lambda row: (-row["net"], row["entry_ts"], row["paper"]))
    count = min(len(campaigns), max(1, round(Fraction(len(campaigns), 20)))) if campaigns else 0
    selected = sorted_campaigns[:count]
    reduced = days.copy()
    for row in selected:
        paper = row["paper"]
        date = row["exit_date"] or max(day for ticker, day in days if ticker == paper)
        reduced[paper, date] -= row["net"]
    return selected, reduced


def _execution_items(calendar, signals, evening, book):
    staged = defaultdict(lambda: {"open": [], "signals": []})
    for (date, slot), row in calendar.items():
        staged[row["open_ts"]]["open"].append((date, slot))
    day_book = book.removeprefix("E_")
    for signal in signals:
        if signal["book"] != day_book:
            continue
        date = signal["date"]
        item = dict(signal, kind="DAY", entry_ts=calendar[date, signal["entry_slot"]]["open_ts"],
                    exit_ts=calendar[date, 13]["open_ts"])
        staged[item["stamp"]]["signals"].append(item)
    if book.startswith("E_"):
        for signal in evening:
            date = signal["date"]
            item = dict(signal, kind="EVENING", stamp=signal["decision_ts"],
                        entry_ts=calendar[date, signal["entry_slot"]]["open_ts"])
            staged[item["stamp"]]["signals"].append(item)
    return staged


def _accept(account, signal, rights, decisions, orders):
    right = signal["paper"], signal["date"], signal["kind"]
    available = account.cash - account.initial_reserved
    if right in rights:
        status = "RIGHT_USED"
    elif account.position is not None:
        status = "OCCUPIED"
    elif account.pending is not None:
        status = "RESERVED"
    elif signal["stamp"] > signal["entry_ts"]:
        status = "LATE_SIGNAL"
    elif available <= 0 or account.reserve_limit <= 0:
        status = "CAPACITY_CASH"
    else:
        status = "ACCEPTED"
    decisions.append(dict(signal, status=status, cash=account.cash, right_used=right in rights,
                          reserved=account.pending["reserve"] if account.pending else Fraction(0),
                          occupied=account.position is not None))
    if status == "ACCEPTED":
        rights.add(right)
        order = dict(signal, status="PENDING", reserve=min(account.reserve_limit, available),
                     q=Fraction(signal.get("q", account.q)))
        account.pending = order
        orders.append(order)


def _fill(account, order, date, slot, stamp, bar, permissions, ledger, campaigns, daily):
    cash = account.cash - account.initial_reserved
    permitted = [row for (paper, when, known), row in permissions.items()
                 if paper == order["paper"] and when == stamp and known <= stamp]
    permission = max(permitted, key=lambda row: row["available_ts"]) if permitted else None
    account.pending = None
    if bar is None:
        order["status"] = "MISSING_OPEN"
    elif permission is not None and not permission["allowed"]:
        order["status"] = "DIV"
    elif stamp > order.get("expires_ts", stamp):
        order["status"] = "EXPIRED"
    else:
        q, price = order["q"], bar["open"]
        if bar["cash_factor"] != 1:
            price *= bar["cash_factor"]
        amount = q * price * (1 + FEE)
        if amount > cash or amount > order["reserve"]:
            order["status"] = "CAPACITY_CASH" if amount > cash else "CAPACITY_RESERVE"
            order["capacity_cash"] = amount > cash
            order["capacity_reserve"] = amount > order["reserve"]
        else:
            fee = q * price * FEE
            account.cash -= amount
            order["status"] = "FILLED"
            position = dict(paper=order["paper"], kind=order["kind"], q=q, entry_ts=stamp,
                            entry_date=date, entry_price=price, exit_ts=order["exit_ts"],
                            exit_date=None, dividend=Fraction(0), fee=fee, daily_basis=price)
            account.position = position
            campaigns.append(position)
            ledger.append(dict(paper=order["paper"], date=date, slot=slot, stamp=stamp,
                               hand="BUY", kind=order["kind"], q=q, price=price,
                               gross=Fraction(0), fee=fee, cash=account.cash))
            daily[order["paper"], date] -= fee


def _sell(account, date, slot, stamp, bar, ledger, daily):
    position = account.position
    if position is None or stamp < position["exit_ts"] or bar is None:
        return
    q, price = position["q"], bar["open"] * bar["cash_factor"]
    fee = q * price * FEE
    account.cash += q * price - fee
    net = linear_money(q, position["entry_price"], price, position["dividend"])["net"]
    position.update(exit_date=date, exit_slot=slot, actual_exit_ts=stamp, net=net,
                    exit_price=price, fee=position["fee"] + fee,
                    late_exit=stamp > position["exit_ts"],
                    forced_overnight=position["kind"] == "DAY" and date != position["entry_date"])
    gross = q * (price - position["entry_price"])
    ledger.append(dict(paper=position["paper"], date=date, slot=slot, stamp=stamp,
                       hand="SELL", kind=position["kind"], q=q, price=price, gross=gross,
                       fee=fee, cash=account.cash))
    daily[position["paper"], date] += q * (price - position["daily_basis"]) - fee
    account.position = None


def _mark_overnight(accounts, marks, daily):
    for paper, account in accounts.items():
        if account.position is not None and paper in marks:
            previous_date, mark = marks[paper]
            position = account.position
            daily[paper, previous_date] += position["q"] * (mark - position["daily_basis"])
            position["daily_basis"] = mark


def settle_book(book, data, calendar, bars, limits, permissions, papers, signals):
    staged = _execution_items(calendar, signals, data["evening"], book)
    accounts = {paper: Account(*(Fraction(limits[paper,][field]) for field in
                                ("cash", "q", "reserve", "initial_reserved")))
                for paper in papers}
    ledger, decisions, orders, campaigns, positions = [], [], [], [], []
    rights, daily, exposure = set(), defaultdict(Fraction), defaultdict(int)
    last_marks, dividends = {}, defaultdict(list)
    for row in data["dividends"]:
        dividends[row["available_ts"]].append(row)
        staged[row["available_ts"]]
    rates = defaultdict(Fraction)
    for row in data["rates"]:
        rates[row["paper"], row["date"]] += Fraction(row["cash_amount"])
    active_date = None
    for stamp, item in sorted(staged.items()):
        opens = sorted(item["open"])
        if opens and opens[0][0] != active_date:
            _mark_overnight(accounts, last_marks, daily)
            active_date = opens[0][0]
        for asof in dividends[stamp]:
            account = accounts[asof["paper"]]
            if asof["entitled"] and account.position is not None:
                value = Fraction(asof["amount"]) * account.position["q"]
                account.position["dividend"] += value
                account.cash += value
                daily[asof["paper"], asof["date"]] += value
        for signal in sorted(item["signals"], key=lambda row: (row["paper"], row["kind"] != "EVENING")):
            _accept(accounts[signal["paper"]], signal, rights, decisions, orders)
        for date, slot in opens:
            for paper, account in accounts.items():
                bar = bars.get((date, paper, slot))
                _sell(account, date, slot, stamp, bar, ledger, daily)
                order = account.pending
                if order is not None and order["entry_ts"] == stamp:
                    _fill(account, order, date, slot, stamp, bar, permissions, ledger, campaigns, daily)
                if date in data["cases"][0]["trade_dates"]:
                    daily[paper, date] += 0
                    positions.append(dict(paper=paper, date=date, slot=slot,
                                          q=account.position["q"] if account.position else Fraction(0)))
                    if account.position and bar is not None:
                        exposure[paper, date] += 1
                if bar is not None:
                    last_marks[paper] = date, bar["close"] * bar["cash_factor"]
    for paper, account in accounts.items():
        if account.pending:
            account.pending["status"] = "EXPIRED"
        if account.position:
            position = account.position
            date, mark = last_marks[paper]
            gross = position["q"] * (mark - position["entry_price"])
            daily[paper, date] += position["q"] * (mark - position["daily_basis"])
            position.update(net=gross + position["dividend"] - position["fee"],
                            censored=True, mark=mark, mark_date=date)
    selected, reduced = remove_best5(campaigns, daily)
    counts = {date: sum(d == date for d, _ in calendar)
              for date, _ in sorted(calendar)}
    money = [dict(paper=paper, date=date, net=value,
                  exposure=Fraction(exposure[paper, date], counts[date]),
                  X=value - rates[paper, date] if exposure[paper, date] else value)
             for (paper, date), value in sorted(daily.items())]
    return dict(decisions=decisions, orders=orders, ledger=ledger, positions=positions,
                daily_money=money, campaigns=campaigns, w5_selected=selected,
                w5_reduced_days=[dict(paper=paper, date=date, net=value)
                                 for (paper, date), value in sorted(reduced.items())])


def evaluate(data):
    case, calendar, bars, previous, limits, papers, permissions = normalized(data)
    events, signals = create_signals(case, calendar, bars, previous, papers)
    books = {book: settle_book(book, data, calendar, bars, limits, permissions, papers, signals)
             for book in BOOKS}
    return dict(events=events, books=books)
