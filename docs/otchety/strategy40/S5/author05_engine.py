"""Exact synthetic-only S5 opening and closing engine."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction


PAPERS = tuple(f"X{i:02}" for i in range(1, 18))
DAY_BOOKS = ("AI", "AD", "A", "BP", "B", "CM", "CQ", "C")
BOOKS = DAY_BOOKS + tuple("E_" + name for name in DAY_BOOKS) + ("E_REF",)
FEE = Fraction("0.0005")
STEP = Fraction("0.01")
ENGINE_TABLES = (
    "events", "decisions", "orders", "ledger", "positions", "daily_money",
    "campaigns", "w5_selected", "w5_reduced_days", "checks",
)


def money(value):
    return Fraction(value)


def exact_bar(o, h, l, c, step):
    return (
        all(price > 0 and price % step == 0 for price in (o, h, l, c))
        and l <= min(o, c) <= max(o, c) <= h
    )


def keyed(rows, columns):
    out = {}
    for row in rows:
        key = tuple(row[column] for column in columns)
        if key in out:
            raise ValueError(f"duplicate {key}")
        out[key] = row
    return out


class Panel:
    def __init__(self, data):
        cases = data["cases"]
        if len(cases) != 1 or cases[0].get("provenance") != "synthetic":
            raise ValueError("synthetic provenance required")
        self.case = cases[0]
        if self.case["type"] not in ("ENGINE", "INVALID"):
            raise ValueError("unknown entry mode")
        self.calendar = keyed(data["calendar"], ("date", "slot"))
        self.bars = keyed(data["bars"], ("date", "paper", "slot"))
        self.close_times = defaultdict(list)
        self.open_times = defaultdict(list)
        self.days = defaultdict(list)
        self.previous = keyed(data["previous_session"], ("date", "paper"))
        self.permissions = defaultdict(list)
        self.evening = defaultdict(list)
        self.units = defaultdict(list)
        self.limits = keyed(data["limits"], ("paper",))
        self.rates = keyed(data["rates"], ("date",))
        self.dividends = keyed(data["dividends"], ("date", "paper"))

        for row in data["units"]:
            self.units[row["paper"]].append(row)
        for ticker in PAPERS:
            if (ticker,) not in self.limits:
                raise ValueError("missing capital")
            limits = self.limits[ticker,]
            if any(money(limits[k]) < 0 for k in ("cash", "q", "reserve", "occupied")):
                raise ValueError("negative capital")
            if money(limits["occupied"]) > money(limits["cash"]) or money(limits["q"]) == 0:
                raise ValueError("invalid initial reserve or quantity")
            known = self.units[ticker]
            if not known or len({r["effective_ts"] for r in known}) != len(known):
                raise ValueError("unknown units")
            for row in known:
                if any(money(row[k]) <= 0 for k in ("price_factor", "cash_factor", "step")):
                    raise ValueError("invalid units")
        for (day, slot), row in self.calendar.items():
            if row["phase"] != ("close", "decision", "sale", "buy"):
                raise ValueError("unknown simultaneous phase")
            if row["open_ts"] >= row["close_ts"]:
                raise ValueError("invalid calendar interval")
            self.days[day].append(slot)
            self.open_times[row["open_ts"]].append((day, slot))
        for day, slots in self.days.items():
            slots.sort()
            if slots != list(range(1, len(slots) + 1)):
                raise ValueError("nonconsecutive calendar")
            for first, following in zip(slots, slots[1:]):
                if self.calendar[day, first]["close_ts"] > self.calendar[day, following]["open_ts"]:
                    raise ValueError("overlapping calendar")
        for key, row in self.bars.items():
            day, paper, slot = key
            calendar = self.calendar[day, slot]
            if (
                row["multiplicity"] != 1 or row["open_ts"] != calendar["open_ts"]
                or row["close_available_ts"] < calendar["close_ts"]
            ):
                raise ValueError("conflicting bar timestamps")
            unit = self.unit(paper, row["open_ts"])
            prices = tuple(money(row[k]) for k in ("O", "H", "L", "C"))
            if not exact_bar(*prices, money(unit["step"])):
                raise ValueError("invalid OHLC or tick")
            multiples = money(unit["price_factor"])
            self.bars[key] = dict(
                row, **dict(zip(("O", "H", "L", "C"), (p * multiples for p in prices))),
                cash_factor=money(unit["cash_factor"]),
            )
            self.close_times[row["close_available_ts"]].append(key)
        for row in data["permissions"]:
            self.permissions[row["paper"], row["open_ts"]].append(row)
        for row in data["evening"]:
            self.evening[row["decision_available_ts"]].append(row)
        self._validate_previous()

    def unit(self, paper, moment):
        candidates = [u for u in self.units[paper] if u["effective_ts"] <= moment]
        if not candidates:
            raise ValueError("missing point-in-time unit")
        return max(candidates, key=lambda u: u["effective_ts"])

    def _validate_previous(self):
        for (day, paper), row in self.previous.items():
            prior = row["previous_date"]
            if prior >= day or prior not in self.days:
                raise ValueError("previous date is invalid")
            available = [self.bars.get((prior, paper, slot)) for slot in self.days[prior]]
            complete = all(bar is not None for bar in available)
            if complete != row["complete"]:
                raise ValueError("incorrect previous completeness")
            if not complete:
                continue
            observed = (
                max(bar["H"] for bar in available),
                min(bar["L"] for bar in available),
                available[-1]["C"],
            )
            declared = tuple(money(row[k]) for k in ("H", "L", "C"))
            stamp = max(bar["close_available_ts"] for bar in available)
            if observed != declared or stamp != row["available_ts"]:
                raise ValueError("incorrect previous OHLC or availability")

    def permission(self, paper, moment):
        available = [r for r in self.permissions[paper, moment] if r["available_ts"] <= moment]
        return max(available, key=lambda r: r["available_ts"]) if available else None


@dataclass
class Slot:
    cash: Fraction
    quantity: Fraction
    reserve_limit: Fraction
    occupied: Fraction
    order: dict = None
    position: dict = None

    @property
    def reserved(self):
        return self.occupied + (self.order["reserve"] if self.order is not None else 0)


def market_snapshot(panel, seen, day, paper, upto, moment):
    others = [symbol for symbol in PAPERS if symbol != paper]
    refs = [panel.previous.get((day, symbol)) for symbol in others]
    if any(r is None or not r["complete"] or r["available_ts"] > moment for r in refs):
        return "MISSING_MARKET", None, None, None
    history, publications = [], []
    for slot in range(1, upto + 1):
        keys = [(day, symbol, slot) for symbol in others]
        if any(key not in seen for key in keys):
            return "MISSING_MARKET", None, None, None
        bars = [panel.bars[key] for key in keys]
        history.append(sum(b["C"] / money(ref["C"]) for b, ref in zip(bars, refs)) / len(others))
        publications.append(max(b["close_available_ts"] for b in bars))
    level = max(history[:3])
    first = next((i for i in range(3, len(history)) if history[i] > level), None)
    if first is None or history[-1] <= level:
        return "UNCONFIRMED", history[-1], level, None
    # The crossing cannot be known before its range, prior closes and prefix.
    publication = max(max(publications[:first + 1]), max(r["available_ts"] for r in refs))
    status = "EARLIER" if publication < moment else "SIMULTANEOUS"
    return status, history[-1], level, publication


class Engine:
    """Event phases: completed information, decision snapshot, sale, purchase."""

    def __init__(self, panel, stress_price=0, stress_time=0):
        self.panel = panel
        self.stress_price = money(stress_price)
        self.stress_time = stress_time
        self.out = {name: [] for name in ENGINE_TABLES}
        self.slots = {}
        for book in BOOKS:
            for paper in PAPERS:
                row = panel.limits[paper,]
                self.slots[book, paper] = Slot(*(money(row[k]) for k in ("cash", "q", "reserve", "occupied")))
        self.seen = set()
        self.first_local = {}
        self.first_pivot = set()
        self.delayed = {}
        self.last = {}
        self.next_order = 0

    def record(self, table, book, paper, day, slot, moment, phase, **fields):
        row = dict(case=self.panel.case["case"], variant=self.panel.case["variant"],
                   book=book, paper=paper, date=day, slot=slot, moment=moment, phase=phase, **fields)
        self.out[table].append(row)
        return row

    def _request(self, book, paper, day, slot, moment, target, exit_at,
                 route="DAY", event_id=None, cutoff=None, quantity=None):
        slot_state = self.slots[book, paper]
        reserve = min(slot_state.reserve_limit, slot_state.cash - slot_state.reserved)
        if slot_state.position or slot_state.order or reserve <= 0:
            self.record("decisions", book, paper, day, slot, moment, 2, status="BLOCKED",
                        route=route, occupied=bool(slot_state.position), reserved=slot_state.reserved,
                        event_id=event_id, target=target, free=slot_state.cash - slot_state.reserved)
            return
        self.next_order += 1
        self.record("decisions", book, paper, day, slot, moment, 2, status="ACCEPTED",
                    route=route, occupied=False, reserved=slot_state.reserved,
                    event_id=event_id, target=target, free=slot_state.cash - slot_state.reserved)
        order = self.record(
            "orders", book, paper, day, slot, moment, 2, order_id=self.next_order,
            route=route, event_id=event_id, target=target, exit_at=exit_at,
            cutoff=target if cutoff is None else cutoff, reserve=reserve,
            quantity=slot_state.quantity if quantity is None else quantity,
            status="ACCEPTED",
        )
        slot_state.order = order

    def _candidate(self, policy, key, moment):
        day, paper, slot = key
        target = self.panel.calendar.get((day, slot + 1 + self.stress_time))
        if target is None or slot + 1 + self.stress_time >= 13:
            return
        if moment > target["open_ts"]:
            for name in (policy, "E_" + policy):
                self.record("decisions", name, paper, day, slot, moment, 2,
                            status="MISSED_OPEN", route="DAY", target=target["open_ts"])
            return
        exit_at = self.panel.calendar[day, 13]["open_ts"]
        for name in (policy, "E_" + policy):
            self._request(name, paper, day, slot, moment, target["open_ts"], exit_at)

    def evaluate_close(self, key, moment):
        day, paper, slot = key
        close = self.panel.bars[key]["C"]
        if (
            not self.panel.calendar[day, slot]["allowed"] or len(self.panel.days[day]) < 13
            or moment < self.panel.case["rights_start"]
        ):
            return
        if slot < 4 or slot > 10:
            if slot == 11 and self.delayed.pop((day, paper, slot), None) is not None:
                for name in ("AD", "A", "E_AD", "E_A"):
                    self.record("events", name, paper, day, slot, moment, 1, status="OUTSIDE_WINDOW")
            return

        level = self.delayed.pop((day, paper, slot), None)
        if level is not None:
            self._candidate("AD", key, moment)
            if self.panel.bars[key]["L"] > level:
                self._candidate("A", key, moment)
            else:
                self.record("events", "A", paper, day, slot, moment, 1,
                            status="FAILED_HOLD", level=level, value=self.panel.bars[key]["L"])

        prefix = [(day, paper, i) for i in range(1, slot + 1)]
        if any(other not in self.seen for other in prefix):
            # The first eligible closed prefix was not observable at this decision.
            self.first_local.setdefault((day, paper), "MISSING_PREFIX")
            self.first_pivot.add((day, paper))
            return
        base = self.panel.previous.get((day, paper))
        if slot == 4 and (not base or not base["complete"] or base["available_ts"] > moment):
            for book in ("BP", "B", "E_BP", "E_B"):
                self.record("events", book, paper, day, slot, moment, 1, status="NOT_READY")
        if base and base["complete"] and base["available_ts"] <= moment:
            pivot = sum(money(base[k]) for k in ("H", "L", "C")) / 3
            if (day, paper) not in self.first_pivot and self.panel.bars[prefix[-2]]["C"] <= pivot < close:
                self.first_pivot.add((day, paper))
                self._candidate("BP", key, moment)
                if any(self.panel.bars[k]["C"] < money(base["L"]) for k in prefix[:-1]):
                    self._candidate("B", key, moment)
        level = max(self.panel.bars[k]["H"] for k in prefix[:3])
        if (day, paper) not in self.first_local and close > level:
            self.first_local[day, paper] = slot
            self.delayed[day, paper, slot + 1] = level
            self._candidate("AI", key, moment)
            status, value, market_level, publication = market_snapshot(
                self.panel, self.seen, day, paper, slot, moment
            )
            self.record("events", "C", paper, day, slot, moment, 1, status=status,
                        value=value, level=market_level, publication=publication)
            if status != "MISSING_MARKET":
                self._candidate("CM", key, moment)
            if status in ("EARLIER", "SIMULTANEOUS"):
                self._candidate("CQ", key, moment)
            if status == "EARLIER":
                self._candidate("C", key, moment)

    def _income(self, day, moment):
        for (book, paper), state in self.slots.items():
            position = state.position
            if position is None:
                continue
            row = self.panel.dividends.get((day, paper))
            if row and row["available_ts"] <= moment and row["entitled"]:
                amount = position["q"] * money(row["amount"])
                state.cash += amount
                position["dividend"] += amount
                self.record("ledger", book, paper, day, 1, moment, 0,
                            order_id=position["order_id"], operation=2, direction="DIVIDEND",
                            q=position["q"], price=0, gross=0, fee=0,
                            dividend=amount, cash=state.cash)

    def _evening(self, row, moment):
        for name in (*("E_" + book for book in DAY_BOOKS), "E_REF"):
            self._request(name, row["paper"], row["date"], None, moment,
                          row["execution"], row["exit_at"], "EVENING", row["evening_id"],
                          row["right_edge"], money(row["q"]))

    def _finish(self, book, paper, day, slot, moment, state, price, censored=False):
        pos = state.position
        fee = FEE * pos["q"] * price if not censored else Fraction(0)
        if not censored:
            state.cash += pos["q"] * price - fee
            self.record("ledger", book, paper, day, slot, moment, 3,
                        order_id=pos["order_id"], operation=3, direction="SELL",
                        q=pos["q"], price=price, gross=pos["q"] * price,
                        fee=fee, dividend=0, cash=state.cash)
        flags = []
        if censored:
            flags.append("CENSORED")
        elif moment > pos["exit_at"]:
            flags.append("LATE_EXIT")
        if not censored and day != pos["date"] and pos["route"] == "DAY":
            flags.append("FORCED_OVERNIGHT")
        gross = pos["q"] * (price - pos["price"])
        net = gross + pos["dividend"] - pos["fee"] - fee
        self.record(
            "campaigns", book, paper, day, slot, moment, 3, order_id=pos["order_id"],
            route=pos["route"], entry=pos["moment"], exit=None if censored else moment,
            entry_day=pos["date"], entry_slot=pos["slot"], status=tuple(flags),
            gross=gross, fees=pos["fee"] + fee, dividend=pos["dividend"], net=net,
        )
        if not censored:
            state.position = None

    def _open(self, day, slot, moment, phase):
        for (book, paper), state in self.slots.items():
            bar = self.panel.bars.get((day, paper, slot))
            position = state.position
            if phase == "sale":
                if position and position["exit_at"] <= moment and bar:
                    self._finish(book, paper, day, slot, moment, state, bar["O"] * bar["cash_factor"] * (1 - self.stress_price))
                continue
            order = state.order
            if not order or order["target"] != moment:
                continue
            state.order = None
            reason = None
            permit = self.panel.permission(paper, moment)
            if not bar:
                reason = "MISSING_OPEN"
            elif permit and not permit["allowed"]:
                reason = permit["reason"]
            elif order["cutoff"] < moment:
                reason = "EXPIRED"
            else:
                price = bar["O"] * bar["cash_factor"] * (1 + self.stress_price)
                q = order["quantity"]
                gross = price * q
                fee = gross * FEE
                limits = []
                if gross + fee > state.cash - state.occupied:
                    limits.append("CAPACITY_CASH")
                if gross + fee > order["reserve"]:
                    limits.append("CAPACITY_RESERVE")
                if limits:
                    reason = limits[0]
                    order["violations"] = tuple(limits)
            if reason:
                order.update(status="EXPIRED", reason=reason, resolved=moment)
            else:
                state.cash -= gross + fee
                order.update(status="FILLED", resolved=moment)
                state.position = dict(q=q, price=price, fee=fee, dividend=Fraction(0),
                                      date=day, slot=slot, moment=moment, route=order["route"],
                                      exit_at=order["exit_at"], order_id=order["order_id"])
                self.record("ledger", book, paper, day, slot, moment, 4,
                            order_id=order["order_id"], operation=1, direction="BUY",
                            q=q, price=price, gross=-gross, fee=fee, dividend=0, cash=state.cash)

    def _expire_unobserved_confirmation(self, day, slot, moment):
        # The confirmation must be public by the one scheduled entry opening.
        for paper in PAPERS:
            pending = self.delayed.pop((day, paper, slot - 1 - self.stress_time), None)
            if pending is None:
                continue
            for book in ("AD", "A", "E_AD", "E_A"):
                self.record("events", book, paper, day, slot, moment, 2,
                            status="MISSING_CONFIRMATION", level=pending)

    def run(self, stop=None):
        p = self.panel
        cutoff = (p.case["right_edge"], 5)
        if stop is not None:
            cutoff = min(cutoff, stop if isinstance(stop, tuple) else (stop, 5))
        moments = sorted(set(p.close_times) | set(p.open_times) | set(p.evening))
        for moment in moments:
            if (moment, 0) > cutoff:
                break
            for day, slot in sorted(p.open_times[moment]):
                if slot == 1:
                    self._income(day, moment)
            if (moment, 1) > cutoff:
                break
            closes = sorted(p.close_times[moment], key=lambda k: (k[0], k[2], k[1]))
            self.seen.update(closes)
            for key in closes:
                day, paper, slot = key
                self.last[paper] = max((day, slot), self.last.get(paper, (day, slot)))
            if (moment, 2) > cutoff:
                break
            for row in sorted(p.evening[moment], key=lambda row: row["evening_id"]):
                self._evening(row, moment)
            for key in closes:
                self.evaluate_close(key, moment)
            for day, slot in sorted(p.open_times[moment]):
                self._expire_unobserved_confirmation(day, slot, moment)
            for phase, stage in (("sale", 3), ("buy", 4)):
                if (moment, stage) <= cutoff:
                    for day, slot in sorted(p.open_times[moment]):
                        self._open(day, slot, moment, phase)
            if (moment, 5) <= cutoff:
                for day, slot in sorted(p.open_times[moment]):
                    for (book, paper), state in self.slots.items():
                        self.record("positions", book, paper, day, slot, moment, 5,
                                    q=state.position["q"] if state.position else 0, cash=state.cash,
                                    reserved=state.reserved)
        if stop is None:
            for (book, paper), state in self.slots.items():
                if state.position:
                    available = self.last.get(paper)
                    if available is None or available[0] < state.position["date"]:
                        day, slot, mark = (state.position[k] for k in ("date", "slot", "price"))
                    else:
                        day, slot = available
                        bar = p.bars[day, paper, slot]
                        mark = bar["C"] * bar["cash_factor"]
                    self._finish(book, paper, day, slot, cutoff[0], state, mark, censored=True)
        return self.out
