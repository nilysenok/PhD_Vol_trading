"""Date-column-only RF inventory probe. Execution requires separate parent GO."""
import argparse
import datetime as dt
import json
import mmap
import os
from pathlib import Path
import re

ROOT = Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
BASE = ROOT / 'moex_volatility/results/final/strategies/msp'
DIRS = ('perstrat_daily_returns', 'extended_daily_returns', 'bcd_extended_daily_returns')
CUT = dt.date(2026, 2, 3)
EXPECTED = 1240
PATH_LIST = Path(__file__).with_name('exact_csv_paths.txt')
HEADERS = {first + suffix for first in (b'', b'date', b'Unnamed: 0') for suffix in
           (b',trading_ret,total_ret,excess_ret',
            b',trading_ret,total_ret,excess_ret,exposure')}
DATE = re.compile(rb'\d{4}-\d{2}-\d{2}')


class StopProbe(Exception):
    def __init__(self, status, reason, **metadata):
        super().__init__(reason)
        self.details = dict(status=status, reason=reason, **metadata)


def stable(st):
    return {k: getattr(st, k) for k in
            ('st_size', 'st_mtime_ns', 'st_ctime_ns', 'st_ino', 'st_dev')}


def inventory():
    return sorted(str(p) for d in DIRS for p in (BASE / d).glob('*.csv'))


def scan_dates(mm, size, cutoff=CUT):
    """mm may be an instrumented fake supporting find and bounded slicing.

    Header <=256 bytes; date tokens exactly10 bytes. No numeric body slicing.
    Future date causes STOP before even finding that row's newline/body quotes.
    """
    # Establish a known metadata first field before touching the header rest.
    # A missing header beginning with a future data row is rejected here,
    # without scanning or materializing that row's numeric payload.
    first_comma = mm.find(b',', 0, min(size, 11))
    if first_comma not in (0, 4, 10) or mm[0:first_comma] not in (b'', b'date', b'Unnamed: 0'):
        raise StopProbe('UNKNOWN', 'unknown first header field')
    end = mm.find(b'\n', first_comma + 1, min(size, 257))
    if end < 0:
        raise StopProbe('UNKNOWN', 'missing/oversized header')
    header = mm[0:end]
    if header.endswith(b'\r'):
        header = header[:-1]
    if header not in HEADERS:
        raise StopProbe('UNKNOWN', 'unsupported date-first numeric header')
    pos, count, first, last = end + 1, 0, None, None
    while pos < size:
        # A YYYY-MM-DD token must be followed immediately by the delimiter.
        # The bounded search never advances into a valid numeric body.
        comma = mm.find(b',', pos, min(pos + 11, size))
        if comma != pos + 10:
            raise StopProbe('UNKNOWN', 'date token width/delimiter', row=count + 1)
        token = mm[pos:comma]
        if DATE.fullmatch(token) is None:
            raise StopProbe('UNKNOWN', 'unsupported date format', row=count + 1)
        try:
            day = dt.date.fromisoformat(token.decode('ascii'))
        except ValueError:
            raise StopProbe('UNKNOWN', 'invalid calendar date', row=count + 1)
        if day > cutoff:
            raise StopProbe('STOP_FUTURE_DATE', 'date exceeds cutoff before body access',
                            row=count + 1, first_future_date=day.isoformat(),
                            accepted_rows=count)
        if last is not None and day <= last:
            raise StopProbe('UNKNOWN', 'non-strictly-increasing dates', row=count + 1)
        # For an accepted date only: locate physical record boundary and reject
        # CSV quoting. find scans bytes but never materializes/decodes numbers.
        newline = mm.find(b'\n', comma + 1, size)
        if newline < 0:
            raise StopProbe('UNKNOWN', 'unterminated physical record', row=count + 1)
        if mm.find(b'"', comma + 1, newline) >= 0:
            raise StopProbe('UNKNOWN', 'quoted body incompatible with numeric writer', row=count + 1)
        first = day if first is None else first
        last, count, pos = day, count + 1, newline + 1
    if not count:
        raise StopProbe('UNKNOWN', 'no dated records')
    return dict(status='BOUNDED', header=header.decode('ascii'), rows=count,
                first_date=first.isoformat(), last_date=last.isoformat())


def probe_file(path, expected_stat):
    path = Path(path)
    if stable(path.stat()) != expected_stat:
        raise StopProbe('UNKNOWN', 'stat drift before open', path=str(path))
    with path.open('rb', buffering=0) as f:
        if stable(os.fstat(f.fileno())) != expected_stat:
            raise StopProbe('UNKNOWN', 'opened descriptor differs', path=str(path))
        if not expected_stat['st_size']:
            raise StopProbe('UNKNOWN', 'empty file', path=str(path))
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            try:
                result = scan_dates(mm, expected_stat['st_size'])
            finally:
                if stable(os.fstat(f.fileno())) != expected_stat or stable(path.stat()) != expected_stat:
                    raise StopProbe('UNKNOWN', 'stat drift during scan', path=str(path))
    return dict(path=str(path), stable_stat=expected_stat, **result)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--go', action='store_true', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(Path('/tmp').resolve()) or output.exists():
        raise SystemExit('exclusive /tmp output required')
    files = inventory()
    expected_files = PATH_LIST.read_text(encoding='utf-8').splitlines()
    if (len(files) != EXPECTED or len(expected_files) != EXPECTED or
            expected_files != sorted(set(expected_files)) or files != expected_files):
        raise SystemExit('inventory differs from exact approved1240 paths')
    stats = {p: stable(Path(p).stat()) for p in files}
    rows, outcome = [], dict(status='BOUNDED_ALL_FILES')
    try:
        for path in files:
            rows.append(probe_file(path, stats[path]))
    except StopProbe as exc:
        outcome = dict(exc.details)
        outcome.setdefault('path', path)
    if inventory() != files or any(stable(Path(p).stat()) != stats[p] for p in files):
        outcome = dict(status='UNKNOWN', reason='inventory/stat drift across whole probe')
    result = dict(cutoff=CUT.isoformat(), expected_files=EXPECTED,
                  completed_files=len(rows), files=rows, outcome=outcome,
                  no_financial_fields_parsed=True, no_payload_hash=True)
    with output.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    return 0 if outcome['status'] == 'BOUNDED_ALL_FILES' else 2


if __name__ == '__main__':
    raise SystemExit(main())
