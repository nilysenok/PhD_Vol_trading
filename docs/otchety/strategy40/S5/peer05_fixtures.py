"""Artificial S5 inputs transcribed from ORACLE01, without expected outputs."""

from copy import deepcopy
from fractions import Fraction


PAPERS = tuple(f"X{i:02}" for i in range(1, 18))
TARGET = PAPERS[0]
PRIOR, DAY, NEXT = "2016-03-14", "2016-03-15", "2016-03-16"
DAY_INDEX = {PRIOR: 0, DAY: 1, NEXT: 2, "2016-03-17": 3}


def time_at(date, slot):
    return DAY_INDEX[date] * 86400 + 36000 + (slot - 1) * 600


def synthetic_case(case, days=None):
    days = {PRIOR: 13, DAY: 13} if days is None else days
    calendar, bars = [], []
    for date, size in days.items():
        for slot in range(1, size + 1):
            stamp = time_at(date, slot)
            calendar.append(dict(date=date, slot=slot, open_ts=stamp,
                                 close_ts=stamp + 600, close_before_open=True))
            for paper in PAPERS:
                old_range = date == PRIOR and slot == 1
                bars.append(dict(date=date, paper=paper, slot=slot, open="100",
                                 high="110" if old_range else "100",
                                 low="90" if old_range else "100", close="100",
                                 close_available_ts=stamp + 600, multiplicity=1))
    return dict(cases=[dict(case=case, kind="ENGINE", provenance="synthetic",
                            trade_dates=[date for date in days if date != PRIOR])],
                calendar=calendar, bars=bars,
                previous_session=[dict(date=DAY, paper=paper, previous=PRIOR,
                                       high="110", low="90", close="100", pivot="100",
                                       complete=True) for paper in PAPERS],
                units=[dict(paper=paper, effective_ts=0, price_factor="1", cash_factor="1",
                            tick="0.01") for paper in PAPERS],
                permissions=[], rates=[], dividends=[], evening=[],
                limits=[dict(paper=paper, cash="200", q="1", reserve="110",
                             initial_reserved="0") for paper in PAPERS])


def bar(data, slot, paper=TARGET, date=DAY):
    return next(row for row in data["bars"]
                if (row["paper"], row["date"], row["slot"]) == (paper, date, slot))


def price(data, slot, close, *, opening=None, low=None, high=None, paper=TARGET, date=DAY):
    opening = close if opening is None else opening
    row = bar(data, slot, paper, date)
    row.update(open=str(opening), close=str(close),
               low=str(min(opening, close) if low is None else low),
               high=str(max(opening, close) if high is None else high))


def remove_bar(data, slot, paper=TARGET, date=DAY):
    data["bars"].remove(bar(data, slot, paper, date))


def limit(data, **updates):
    next(row for row in data["limits"] if row["paper"] == TARGET).update(updates)


def prohibit(data, slot):
    stamp = time_at(DAY, slot)
    data["permissions"].append(dict(paper=TARGET, open_ts=stamp, available_ts=stamp,
                                    allowed=False))


def evening(data, stamp, slot):
    data["evening"].append(dict(evening_id=f"REF-{len(data['evening']) + 1}", paper=TARGET,
                               date=DAY, decision_ts=stamp, entry_slot=slot,
                               expires_ts=time_at(DAY, slot), exit_ts=time_at(NEXT, 1),
                               q="1"))


def a_inputs(case, days=None):
    data = synthetic_case(case, days)
    for slot, close in ((4, 101), (5, 101), (6, 102)):
        price(data, slot, close)
    if any(row["date"] == DAY and row["slot"] == 13 for row in data["calendar"]):
        price(data, 13, 105)
    return data


def b_inputs(case):
    data = synthetic_case(case)
    for slot, close in ((1, 89), (2, 95), (3, 100), (4, 101),
                        (5, 103), (6, 102), (13, 104)):
        price(data, slot, close)
    return data


def c_inputs(case):
    data = synthetic_case(case)
    for paper in PAPERS[1:]:
        price(data, 4, 101, paper=paper)
        price(data, 5, 102, paper=paper)
    for slot, close in ((5, 101), (6, 102), (7, 103)):
        price(data, slot, close)
    return data


def engine_cases():
    cases = {}

    def add(data):
        cases[data["cases"][0]["case"]] = data
        return data

    add(a_inputs("F01"))
    data = add(a_inputs("F02"))
    price(data, 5, 102, opening=101, low=100, high=102)
    price(data, 7, 106)
    remove_bar(add(a_inputs("F03a")), 5)
    remove_bar(add(a_inputs("F03b")), 4)
    add(b_inputs("F04"))
    price(add(b_inputs("F04e")), 1, 90)
    data = add(b_inputs("F04p"))
    price(data, 4, 100)
    price(data, 5, 101, opening=103)
    price(data, 7, 102)
    price(add(b_inputs("F05")), 1, 91, opening=89)
    data = add(b_inputs("F05g"))
    price(data, 1, 91, opening=89)
    remove_bar(data, 2)
    add(c_inputs("F06"))
    for name in ("F07s", "F07n"):
        data = add(c_inputs(name))
        for paper in PAPERS[1:]:
            price(data, 4, 100, paper=paper)
            if name == "F07n":
                price(data, 5, 100, paper=paper)
    remove_bar(add(c_inputs("F07m")), 5, PAPERS[1])
    for name, slot, offset in (("F07l", 5, 1), ("F07t", 4, 0), ("F07tl", 4, 1)):
        bar(add(c_inputs(name)), slot, PAPERS[1])["close_available_ts"] = time_at(DAY, 6) + offset
    prohibit(add(a_inputs("F08d")), 6)
    price(add(synthetic_case("F08u")), 3, 101)
    data = add(synthetic_case("F08w"))
    price(data, 10, 101)
    price(data, 11, 102)
    add(a_inputs("F08c", {PRIOR: 13, DAY: 12}))
    for name, days in (("F09a", {PRIOR: 13, DAY: 14}),
                       ("F09b", {PRIOR: 13, DAY: 13, NEXT: 13}),
                       ("F09c", {PRIOR: 13, DAY: 13})):
        data = add(a_inputs(name, days))
        remove_bar(data, 13)
        if name == "F09a":
            price(data, 14, 104)
        if name == "F09b":
            price(data, 1, 104, date=NEXT)
    for name, reserve in (("F08e", "105.0525"), ("F08r", "105.05"), ("F08f", "105.05")):
        data = add(a_inputs(name))
        price(data, 6, 105)
        limit(data, reserve=reserve)
        if name == "F08f":
            limit(data, cash=reserve)

    for name in ("F10a", "F10b", "F10c", "F10d", "F10e", "F10f", "F10r"):
        data = add(a_inputs(name, {PRIOR: 13, DAY: 16, NEXT: 13}))
        for slot, close in ((14, 104), (15, 103), (16, 103)):
            price(data, slot, close)
        price(data, 1, 104, date=NEXT)
        if name in ("F10e", "F10f"):
            prohibit(data, 6)
        signal_slot, subsecond, entry_slot = {
            "F10a": (8, 0, 8), "F10b": (13, 1, 14), "F10c": (13, 0, 14),
            "F10d": (6, 0, 6), "F10e": (6, 0, 7), "F10f": (6, 1, 7),
            "F10r": (6, -1, 7),
        }[name]
        evening(data, time_at(DAY, signal_slot) + subsecond, entry_slot)
        if name == "F10e":
            evening(data, time_at(DAY, 7) + 1, 8)
    return cases


def finance_cases():
    result = {"W00": ([], {(TARGET, DAY): Fraction(7)})}
    for size, name in ((20, "W20"), (50, "W50")):
        campaigns, daily = [], {}
        width = 10 if size == 20 else 17
        for index in range(size):
            group, slot = divmod(index, width)
            date = (DAY, NEXT, "2016-03-17")[group]
            paper = PAPERS[slot]
            value = Fraction(index + 1, 10 if size == 20 else 100)
            if size == 50 and index in (0, 1, 17):
                value = Fraction(3)
            campaigns.append(dict(id=f"j{index + 1}", paper=paper, entry_ts=time_at(date, 2),
                                  exit_date=date, net=value))
            daily[paper, date] = value
        if size == 20:
            daily[PAPERS[9], NEXT] += Fraction("1.25")
        result[name] = campaigns, daily
    result["WO"] = ([dict(id="j1", paper=TARGET, entry_ts=time_at(DAY, 2),
                          exit_date=None, net=Fraction(4))],
                    {(TARGET, DAY): Fraction(1), (TARGET, NEXT): Fraction(3)})
    result["Wmulti"] = ([
        dict(id=f"j{i + 1}", paper=TARGET, entry_ts=i, exit_date=DAY,
             net=Fraction(i + 1)) for i in range(50)
    ], {(TARGET, DAY): Fraction(1275)})
    return result


def artificial_failures():
    cases = {}
    for key in ("duplicate", "ohlc", "zero", "step", "units", "pivot",
                "phase", "cash", "provenance", "fullness"):
        data = a_inputs(f"INVALID_{key}")
        if key == "duplicate":
            data["bars"].append(deepcopy(bar(data, 4)))
        elif key in ("ohlc", "zero", "step"):
            field, value = {"ohlc": ("low", "102"), "zero": ("open", "0"),
                            "step": ("close", "101.001")}[key]
            bar(data, 4)[field] = value
        elif key == "units":
            data["units"] = data["units"][1:]
        elif key == "pivot":
            data["previous_session"][0]["pivot"] = "101"
        elif key == "phase":
            data["calendar"][1]["close_before_open"] = None
        elif key == "cash":
            limit(data, cash="-1")
        elif key == "provenance":
            data = {"cases": [dict(provenance="history")]}
        elif key == "fullness":
            data["previous_session"][0]["complete"] = False
        cases[key] = data
    return cases
