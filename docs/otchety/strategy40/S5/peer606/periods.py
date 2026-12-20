"""Calendar and monetary checks on normalized rows, independent of packet column order."""
from datetime import date
from itertools import product
from math import fsum, isfinite
import re

from .invariants import natural, require, same_keys
from .universe import BOOKS, YEARS


def quarter(period):
    require(re.fullmatch(r'[0-9]{4}-(0[1-9]|1[0-2])', period), 'month', period)
    return period[:4] + 'Q' + str(1 + (int(period[5:])-1)//3)


def calendar(years, months, quarters, symbols, per_year, per_quarter):
    """Check all 25 books and the full 17-by-period grid, including idle names."""
    require(len(set(symbols)) == 17, 'symbols')
    all_years = {year for years0 in YEARS.values() for year in years0}
    expected = set(months[BOOKS[0]])
    for p in BOOKS:
        same_keys(months[p], expected, ('month grid', p))
        same_keys(years[p], all_years, ('years', p))
        same_keys(quarters[p], set(map(quarter, months[p])), ('quarters', p))
    require({int(label[:4]) for label in expected} == all_years, 'period years')
    observed = set(map(quarter, expected))
    same_keys(per_year, product(range(25), symbols, all_years), 'ticker_year')
    same_keys(per_quarter, product(range(25), symbols, observed), 'ticker_quarter')
    return len(expected), len(observed)


def number(v):
    require(v is not None and type(v) is not bool and v != '', 'required number', v)
    x = float(v)
    require(isfinite(x), 'nonfinite', v)
    return x


def flag(v):
    require(v in ('True','False'), 'bool', v)
    return v == 'True'


def flows(row, check, where):
    gn, gi, body, dv, fee, net, load, xs, turns = (
        number(row[k]) for k in ('gn','gi','b','dv','fee','net','rf','xs','u'))
    require(fee >= 0 and turns >= 0, where, 'fee or turnover')
    check.close(fsum((gn,gi,body,dv,-fee)), net, (where, 'net'))
    check.close(net-load, xs, (where, 'excess'))
    check.close(.0005*turns, fee, (where, 'turnover'))


def cross_totals(rows, totals, fields, check, where, scale=1):
    for name in fields:
        x = fsum(number(r[name]) for r in rows) / scale
        check.close(x, number(totals[name]), (where, name))


def panel_check(a, b, daily, common, overlaps, where):
    """Upper and lower bounds for intersections of sets of financial dates."""
    union = natural(daily)
    i, j, both, shared = map(natural, (a, b, common, overlaps))
    require(max(0, i+j-union) <= both <= min(i,j) <= max(i,j) <= union,
            where, 'joint dates', i,j,both,union)
    require(shared <= both, where, 'shared date with same-name exposure')


def month_dates(times):
    result = set()
    for t in times:
        day = date.fromisoformat(t)
        require(2015 <= day.year and day <= date(2021,12,30), 'outside R', t)
        require(day not in result, 'duplicate date', t)
        result.add(day)
    return {f'{d.year}-{d.month:02}' for d in result}
