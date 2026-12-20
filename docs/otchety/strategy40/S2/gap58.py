"""Price-only development diagnostic. No input is opened on import."""

import argparse
from collections import Counter
import hashlib
import json
from math import fsum, isfinite
from pathlib import Path
import re
import sys

from model58 import Bar, Session, Settings, T0, diagnose_gaps


NAMES = (
    "AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX",
    "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR",
)
WARMUP = "2014-06-02"
START = "2015-03-27"
END = "2021-12-30"
UPPER = "2021-12-31"
EXPECTED_ROWS = 1_896_587
EXPECTED_DAYS = 1_709
AUCTION_OPEN = 590
AUCTION_CLOSE = 1120
SLOTS = tuple(range(T0, AUCTION_CLOSE + 1, 10))
CAPITAL = 10_000_000
COLUMNS = ("ticker", "datetime", "open", "high", "low", "close", "sessiya")
SOURCE_SUFFIX = ("out", "pravila", "razrabotka", "bars_10m.parquet")
SCENARIOS = (
    ("base_2bp", 2, False, 1.0),
    ("price_7bp", 7, False, 1.0),
    ("price_12bp", 12, False, 1.0),
    ("one_bar_later", 2, True, 1.0),
    ("half_nominal", 2, False, 0.5),
    ("combined", 7, True, 0.5),
)
CONTRASTS = (
    ("A_minus_touch", "A", "Aкасание"),
    ("B_minus_same_delay", "B", "Bзадержка"),
    ("C_minus_A", "C", "A"),
    ("B_minus_A", "B", "A"),
)


def load_bars(path, expected_hash):
    """Read only the externally pinned physical equities development file."""
    import pandas as pd
    import pyarrow.parquet as pq

    path = Path(path).resolve(strict=True)
    if path.parts[-len(SOURCE_SUFFIX):] != SOURCE_SUFFIX or not path.is_file():
        raise ValueError("expected physical out/pravila/razrabotka/bars_10m.parquet")
    if not re.fullmatch(r"[a-f0-9]{64}", expected_hash):
        raise ValueError("an externally verified SHA-256 is required")

    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != expected_hash:
            raise ValueError("development bars SHA-256 mismatch")
        source.seek(0)
        metadata = pq.ParquetFile(source).metadata
        if metadata.num_rows != EXPECTED_ROWS:
            raise ValueError("unexpected physical row count")
        source.seek(0)
        table = pq.read_table(
            source,
            columns=list(COLUMNS),
            filters=[
                ("datetime", ">=", pd.Timestamp(WARMUP).to_pydatetime()),
                ("datetime", "<", pd.Timestamp(UPPER).to_pydatetime()),
            ],
        )
    frame = table.to_pandas()
    time = frame["datetime"]
    if (
        len(frame) != EXPECTED_ROWS
        or time.isna().any()
        or time.dt.tz is not None
        or time.min().date().isoformat() != WARMUP
        or time.max().date().isoformat() != END
        or set(frame["ticker"].unique()) != set(NAMES)
    ):
        raise ValueError("unexpected development dates, timezone, or ticker universe")
    return frame


def quote_bar(minute, opening, high, low, close):
    usable_open = isfinite(opening) and opening > 0
    full = (
        usable_open
        and all(isfinite(x) and x > 0 for x in (high, low, close))
        and low <= min(opening, close) <= max(opening, close) <= high
    )
    return Bar(
        open=opening, high=high, low=low, close=close, full=full,
        open_available=usable_open and minute != AUCTION_CLOSE,
        close_available=full,
    )


def comparable_units(ticker, date):
    # The unadjusted IRAO 100:1 change in K12 is excluded with the old scale.
    # VTBR is already on one price scale throughout physical development.
    return ticker != "IRAO" or date > "2015-01-20"


def make_panel(frame):
    """Use K12's calendar, while keeping missing stock sessions on that calendar."""
    dates = frame["datetime"].dt.normalize()
    # K12 defines the common calendar by presence on at least 9 of 17 stocks.
    count = frame.assign(date=dates).groupby("date")["ticker"].nunique()
    observed = [value.date().isoformat() for value in count[count >= 9].index]
    evaluation_dates = [value for value in observed if value >= START]
    if (
        len(evaluation_dates) != EXPECTED_DAYS
        or evaluation_dates[0] != START
        or evaluation_dates[-1] != END
    ):
        raise ValueError("common K12 development calendar does not match 1709 dates")

    minute = frame["datetime"].dt.hour * 60 + frame["datetime"].dt.minute
    main = frame.loc[
        (frame["sessiya"] == "osnovnaya") & (minute >= AUCTION_OPEN)
        & (minute <= AUCTION_CLOSE)
    ].assign(date=dates, minute=minute)
    main = main.loc[main["date"].dt.strftime("%Y-%m-%d").isin(observed)]
    if (
        (main["minute"] % 10 != 0).any()
        or (main["datetime"] != main["datetime"].dt.floor("min")).any()
        or main.duplicated(["ticker", "date", "minute"]).any()
    ):
        raise ValueError("off-grid or duplicate main-session observations")

    day_by_date = {date: i for i, date in enumerate(observed)}
    groups = {}
    seen = set()
    for ticker, date, minute, opening, high, low, close in main[
        ["ticker", "date", "minute", "open", "high", "low", "close"]
    ].itertuples(index=False, name=None):
        day = day_by_date[date.date().isoformat()]
        key = (day, ticker)
        seen.add(key)
        if minute != AUCTION_OPEN:
            groups.setdefault(key, {})[minute] = quote_bar(
                minute, float(opening), float(high), float(low), float(close)
            )

    panel = []
    for day, date in enumerate(observed):
        for ticker in NAMES:
            key = (day, ticker)
            panel.append(
                Session(
                    day=day, ticker=ticker, slots=SLOTS, last_slot=AUCTION_CLOSE,
                    bars=groups.get(key, {}), units_verified=comparable_units(ticker, date),
                    trading=True, source_available=key in seen,
                )
            )
    return observed, panel, int((count < 9).sum())


def report_arm(result, evaluation, dates):
    first = evaluation[0]
    buys = [fill for fill in result.fills if fill.side == "buy" and fill.day >= first]
    sells = [fill for fill in result.fills if fill.side == "sell" and fill.day >= first]
    orders = [order for order in result.orders if order.day >= first]
    reasons = Counter(
        reason for (day, _), reason in result.reasons.items() if day >= first
    )
    daily_bp = [result.daily[day] * 10000 / CAPITAL for day in evaluation]
    if any(not isfinite(value) for value in daily_bp):
        raise ValueError("nonfinite price diagnostic result")
    net = fsum(result.daily[day] for day in evaluation)
    commission = fsum(fill.commission for fill in buys + sells)
    return {
        "daily_bp": daily_bp,
        "net_rub": net,
        "before_commission_rub_after_price_adjustment": net + commission,
        "commissions_rub": commission,
        "mean_day_bp": fsum(daily_bp) / len(daily_bp),
        "orders": len(orders),
        "entries": len(buys),
        "entry_dates": len({fill.day for fill in buys}),
        "entry_tickers": dict(sorted(Counter(fill.ticker for fill in buys).items())),
        "entry_dates_count_by_year": dict(sorted(Counter(
            dates[day][:4] for day in {fill.day for fill in buys}
        ).items())),
        "exits": dict(sorted(Counter(fill.reason for fill in sells).items())),
        "event_reasons": dict(sorted(reasons.items())),
        "target_passed_at_entry": sum(day >= first for day, _ in result.crossed_before_entry),
        "deadline_violations": sum(day >= first for day, _ in result.violations),
        "unclosed_at_end": sorted(result.remaining),
        "intraday": result.intraday,
    }


def coverage(panel, start):
    rows = [session for session in panel if session.day >= start]
    result = {}
    for ticker in NAMES:
        stock = [session for session in rows if session.ticker == ticker]
        result[ticker] = {
            "calendar_days": len(stock),
            "main_session_not_observed": sum(not s.source_available for s in stock),
            "units_masked": sum(not s.units_verified for s in stock),
            "t0_unavailable": sum(s.bar(T0).closing() is None for s in stock),
            "last_close_unavailable": sum(
                s.bar(AUCTION_CLOSE).closing() is None for s in stock
            ),
        }
    return result


def summarize(dates, panel, source_hash, excluded_calendar_dates):
    first = dates.index(START)
    evaluation = list(range(first, len(dates)))
    scenarios = {}
    for name, bp, delay, fill in SCENARIOS:
        raw = diagnose_gaps(
            panel, allow_fractional_unfiltered=True,
            cfg=Settings(capital=CAPITAL, adverse_bp=bp, delay=delay, fill=fill, trade_from=first),
        )
        arms = {arm: report_arm(result, evaluation, dates) for arm, result in raw.items()}
        contrasts = {}
        for label, left, right in CONTRASTS:
            a, b = arms[left], arms[right]
            delta = [x - y for x, y in zip(a["daily_bp"], b["daily_bp"])]
            left_entries = {(f.day, f.ticker) for f in raw[left].fills if f.side == "buy"}
            right_entries = {(f.day, f.ticker) for f in raw[right].fills if f.side == "buy"}
            early = [p for p, day in zip(delta, evaluation) if dates[day] < "2019-01-01"]
            late = delta[len(early):]
            contrasts[label] = {
                "mean_day_bp": fsum(delta) / len(delta),
                "mean_day_bp_2015_2018": fsum(early) / len(early) if early else None,
                "mean_day_bp_2019_2021": fsum(late) / len(late) if late else None,
                "common_entry_events": len(left_entries & right_entries),
                "left_only_entry_events": len(left_entries - right_entries),
                "right_only_entry_events": len(right_entries - left_entries),
            }
        scenarios[name] = {
            "price_adverse_bp_per_side": bp, "one_bar_delay": delay,
            "nominal_fraction": fill, "arms": arms, "contrasts": contrasts,
        }
    return {
        "kind": "price_only_diagnostic_no_selection",
        "source_sha256": source_hash,
        "evaluation_dates": dates[first:],
        "warmup_calendar_days": first,
        "calendar_dates_with_fewer_than_nine_names": excluded_calendar_dates,
        "tickers": list(NAMES),
        "capital_rub": CAPITAL,
        "coverage": coverage(panel, first),
        "scenarios": scenarios,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--authorized-price-diagnostic", action="store_true", required=True)
    args = parser.parse_args()
    frame = load_bars(args.bars, args.sha256)
    dates, panel, excluded = make_panel(frame)
    result = summarize(dates, panel, args.sha256, excluded)
    json.dump(result, sys.stdout, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
