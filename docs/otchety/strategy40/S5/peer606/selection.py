"""Reconcile the 516 exact selection differences and the coverage of all omissions."""
from collections import Counter

from .invariants import check_folds, natural, require, same_keys
from .packet import sensitivity
from .periods import number, flag
from .universe import D_KEYS, STAT_KEYS, YEARS, MAIN, support_keys


def optional(fn, text):
    return None if text == '' else fn(text)


def as_sign(text):
    v = number(text)
    require(v in (-1, 0, 1), 'sign', text)
    return int(v)


def read_row(row, mass_col, check, key):
    fields = []
    for method in ('original','fresh','exact'):
        fields.append((
            row[method+'_num'], row[method+'_den'], optional(as_sign, row[method+'_sign']),
            optional(number, row[method]), optional(number, row[method+'_m1']),
            optional(number, row[method+'_m2'])))
    return sensitivity(natural(row[mass_col]), fields, optional(flag, row['stable']), check, key)


def omission_keys(symbols):
    years = sorted(y for period in YEARS.values() for y in period)
    for stat in STAT_KEYS:
        for axis, keys in [('P', symbols), ('Y', map(str, years))]:
            for key in keys:
                yield (*stat, axis, key)


def active_axes(rows, symbols):
    require(len(set(symbols)) == 17, 'symbols')
    same_keys(rows, omission_keys(symbols), '2976 omissions')
    removed = 0
    for (a,b,part,metric,axis,key), row in rows.items():
        valid = axis == 'P' or natural(key) in YEARS[part]
        require(flag(row['active']) == valid, 'inactive omission', a,b,part,metric,axis,key)
        removed += not valid
    require(removed == 434, 'inactive rows', removed)


def groups(rows, tests):
    same_keys(rows, support_keys(), '290 coverage groups')
    require(Counter(key[0][-1] for key in rows) == {'A':86,'B':102,'C':102}, 'groups')
    require(Counter(key[0] for key in tests) == {'A':62,'B':70,'C':70}, 'tests')


def check_selection(rows, symbols, mass_col, compare):
    symbols = tuple(symbols)
    require(len(set(symbols)) == 17 and len(symbols) == 17, 'symbols')
    expected = ((*key, omission) for key in D_KEYS
                for omission in ('all', *symbols, *map(str, YEARS[key[2]])))
    same_keys(rows, expected, '516 selections')
    totals = Counter()
    bases, by_symbol = {}, {}
    for key in D_KEYS:
        def get(omission):
            k = (*key, omission)
            item = read_row(rows[k], mass_col, compare, k)
            totals['all' if omission == 'all' else 'omitted'] += 1
            if item.stable is None:
                totals['undefined'] += 1
            elif not item.stable:
                totals['unstable'] += 1
            else:
                totals[{1:'plus',0:'zero',-1:'minus'}[item.signs[0]]] += 1
            return item

        tickers = {ticker: get(ticker) for ticker in symbols}
        years = {y: get(str(y)) for y in YEARS[key[2]]}
        base = get('all')
        bases[key] = base
        by_symbol[key] = check_folds(base, tickers, years, symbols, YEARS[key[2]])
    require(totals['all'] == 24 and totals['omitted'] == 492, 'fold counts')
    return bases, by_symbol, totals


def coverage(days, names):
    days, names = natural(days), natural(names)
    require(names <= 17, 'coverage tickers', names)
    return days >= 20 and names >= 5


def support_result(rows, day_field, ticker_field, passed_field):
    result = Counter()
    rejected = []
    for key, row in rows.items():
        ok = coverage(row[day_field], row[ticker_field])
        expected = 'PASS' if ok else 'INSUFFICIENT'
        require(row[passed_field] == expected, 'support decision', key)
        if ok:
            result[key[0][-1]] += 1
        else:
            rejected.append(key)
    require(sum(result.values()) + len(rejected) == 290, 'support decisions')
    return {a:result[a] for a in MAIN}, rejected
