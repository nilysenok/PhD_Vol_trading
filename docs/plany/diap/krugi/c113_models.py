"""C113. Exact background moments, with no reads, returns or trading."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, time
from fractions import Fraction

from c109_spec import GROUPS
from c111_values import counts, integer, ratio, shrink_strength, strategy_name, decode_int

TICKERS = sorted(name for group in GROUPS for name in group)
CELLS = [format(i, '04b') for i in range(16)]
KEYS = ['*', *CELLS, *(f'{c}:{z}' for c in CELLS for z in range(2))]
LIMITS = {'S5': Fraction(289, 500), 'S6': Fraction(307, 500)}


def stamp(value):
    if type(value) is not datetime or value.tzinfo is not None:
        raise ValueError('Naive MSK datetime required')
    return value


def bit(x):
    if integer(x) not in (0, 1):
        raise ValueError('Binary integer required')
    return str(x)


def cell(c):
    if type(c) is not tuple or len(c) != 4:
        raise ValueError('Four-bit cell required')
    return ''.join(map(bit, c))


def selected_rows(rows, strategy, cutoff):
    result, seen = [], set()
    for row in rows:
        start = stamp(row['start'])
        if start < datetime(2014, 1, 1) or start+timedelta(minutes=10) >= cutoff:
            continue
        end = stamp(row['end'])
        if end >= cutoff:
            continue
        ticker = row['ticker']
        index = TICKERS.index(ticker)
        physical = (ticker, start.date())
        day = datetime.combine(start.date(), time())
        k = (start.toordinal()+index) % (41 if strategy == 'S5' else 36)
        if start.weekday() >= 5 or start != day+timedelta(minutes=660+10*k):
            raise ValueError('Off schedule')
        first_exit_day = day+timedelta(days=3 if start.weekday() == 4 else 1)
        if end.time() != time() or end <= first_exit_day or physical in seen:
            raise ValueError('Bad label availability or duplicate stock-day')
        seen.add(physical)
        counts(row['W'], row['A'])
        result.append((start, ticker, cell(row['c']), bit(row['z']), integer(row['Y']), row['W'], row['A']))
    return sorted(result)


def transport(items, shift):
    by_name = defaultdict(list)
    for i, row in enumerate(items):
        by_name[row[1]].append(i)
    for ids in by_name.values():
        for j, i in enumerate(ids):
            donor = ids[(j+17) % len(ids)] if shift else i
            c, flag = items[donor][2:4]
            yield c, flag, items[i][4:]


def fit(rows, strategy, cutoff, lam=100, shift=False):
    strategy_name(strategy)
    shrink_strength(lam)
    if type(shift) is not bool or stamp(cutoff).year < 2015 or cutoff.month not in (1, 7):
        raise ValueError('Invalid snapshot options')
    if cutoff.day != 1 or cutoff.time() != time():
        raise ValueError('Invalid snapshot date')
    items = selected_rows(rows, strategy, cutoff)
    output = dict(strategy=strategy, cutoff=cutoff.isoformat(), lam=lam, shift=shift,
        status='COLD', N=len(items), selected=[r[1]+'|'+r[0].isoformat() for r in items], buckets={})
    if len(items) < 1000:
        return output
    n, sums, hist = Counter(), Counter(), defaultdict(Counter)
    for c, flag, (y, w, a) in transport(items, shift):
        for key in ('*', c, c+':'+flag):
            n[key] += 1
            sums[key] += y
            if ':' not in key:
                hist[key][w, a] += 1
    for key in KEYS:
        joint = [[str(w), str(a), count] for (w, a), count in sorted(hist[key].items())]
        output['buckets'][key] = dict(n=n[key], sum=str(sums[key]), joint=joint)
    output['status'] = 'VALID'
    return output


def joint_total(bucket):
    return sum((ratio(decode_int(w), decode_int(a))*integer(n,'count',1)
                for w, a, n in bucket['joint']), Fraction())


def score(snapshot, c, mechanism):
    key = cell(c)
    if integer(mechanism) not in (1, 2, 3):
        raise ValueError('Bad mechanism')
    limit = LIMITS[strategy_name(snapshot['strategy'])]
    lam = shrink_strength(snapshot['lam'])
    n = integer(snapshot['N'], 'N', 0)
    if snapshot['status'] == 'COLD' and n < 1000 and snapshot['buckets'] == {}:
        return None, None, False
    if n < 1000 or snapshot['status'] != 'VALID' or set(snapshot['buckets']) != set(KEYS):
        raise ValueError('Incomplete snapshot')
    all_rows, group, native = (snapshot['buckets'][k] for k in ('*', key, key+':1'))
    denominator = integer(group['n'], 'group size', 0)+lam
    m0 = Fraction(decode_int(all_rows['sum']), n)
    mean = (decode_int(group['sum'])+lam*m0)/denominator
    if mechanism == 3:
        mean = (decode_int(native['sum'])+lam*mean)/(integer(native['n'], 'native size', 0)+lam)
    r = (joint_total(group)+lam*joint_total(all_rows)/n)/denominator
    return mean, r, mean > 150000 and (mechanism != 2 or r > limit)
