"""Independent immutable C112 definitions. No I/O, models or market reader."""
import pandas as pd

CENTRES = tuple(f'C112:S{s}-{m}' for s in (5, 6) for m in (1, 2, 3))
CONTROLS = ('C112:CTRL-S5', 'C112:CTRL-S6')
VARIANTS = {1: (None, 'BODY_ONLY', 'CLV_ONLY'),
            2: (None, 'K0', 'K2'), 3: (None, 'R0', 'R2')}
EVENT_COLUMNS = ['source_id', 'ticker', 'strategy', 'bar', 'signal_start',
    'signal_time', 'signal_date', 'source_ready', 'quota_burned', 'common_ready',
    'admission_ready', 'reason', 'L_star', 'A14', 'Vbar20', 'C', 'volume', 'Wstd',
    'A20', 'Q0', *[f'x{i}' for i in range(4)], *[f'b{i}' for i in range(4)]]
MODEL_COLUMNS = ['policy_id', 'year', 'cutoff', 'status', 'model_id',
                 'requests', 'trained', 'teacher_requests']


def definition(name, variant=None):
    parts = name.split(':')
    if len(parts) == 3:
        if variant is not None and variant != parts[2]:
            raise ValueError('Contradictory C112 variant')
        variant, name = parts[2], ':'.join(parts[:2])
    if name not in CENTRES:
        raise ValueError('Unknown fixed C112 policy')
    strategy, mechanism = name.split(':')[1].split('-')
    mechanism = int(mechanism)
    if variant not in VARIANTS[mechanism]:
        raise ValueError('Unknown fixed C112 variant')
    return strategy, mechanism, name+(':'+variant if variant else '')


def in_window(start, strategy):
    start = pd.Timestamp(start)
    minute = start.hour*60+start.minute
    return start.weekday() < 5 and 660 <= minute < (1070 if strategy == 'S5' else 1020)


def cap_time(entry, strategy):
    entry = pd.Timestamp(entry).normalize()
    dates, day = [], entry
    while len(dates) < 6:
        day += pd.Timedelta(days=1)
        if day.weekday() < 5:
            dates.append(day)
    ordinary = dates[0]+pd.Timedelta(minutes=630 if strategy == 'S5' else 610)
    return min(ordinary, dates[5]+pd.Timedelta(minutes=600))


def domain(row, source_id, bar):
    import math
    values = [float(row[k]) for k in ('open', 'high', 'low', 'close', 'volume')]
    o, h, l, c, v = values
    valid = all(math.isfinite(x) for x in values)
    valid = valid and min(o, h, l, c) > 0 and v >= 0
    valid = valid and h >= max(o, c) and l <= min(o, c) and h >= l
    if not valid:
        raise ValueError(f'DOMAIN_ERROR source_id={source_id} bar={bar} time={row["vremya"]}')
