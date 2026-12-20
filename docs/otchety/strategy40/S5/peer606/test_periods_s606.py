from itertools import product
from math import inf
import pytest
from peer606.invariants import Compare
from peer606.periods import (
    calendar, quarter, flows, number, flag, panel_check, cross_totals, month_dates,
)
from peer606.universe import BOOKS


def mock_calendar():
    years = dict.fromkeys(BOOKS, set(range(2015, 2022)))
    months = dict.fromkeys(BOOKS, {f'{y}-{m}' for y in range(2015, 2022) for m in ['02','08']})
    quarters = dict.fromkeys(BOOKS, {quarter(s) for s in months['REF']})
    symbols = set(map(str, range(17)))
    y = set(product(range(25), symbols, years['REF']))
    q = set(product(range(25), symbols, quarters['REF']))
    return years, months, quarters, symbols, y, q


def test_sparse():
    data = mock_calendar()
    assert calendar(*data) == (14,14)
    assert month_dates(['2015-02-01','2015-02-03','2021-12-30']) == {'2015-02','2021-12'}
    assert {quarter(f'2018-{m:02}') for m in range(1,13)} == {
        '2018Q1','2018Q2','2018Q3','2018Q4'}


@pytest.mark.parametrize('bad', ['skip', 'month', 'swap', 'name', 'year', 'name_year'])
def test_bad_sparse(bad):
    years, months, quarters, symbols, y, q = mock_calendar()
    if bad == 'skip':
        del quarters['A']
    elif bad == 'month':
        months['B'] = months['B'] - {'2016-02'} | {'2016-01'}
    elif bad == 'swap':
        quarters['C'] = quarters['C'] - {'2017Q3'} | {'2017Q4'}
    elif bad == 'name':
        q.remove((15,'16','2017Q3'))
        q.add((15,'17','2017Q3'))
    elif bad == 'year':
        years['REF'] = set(range(2015,2021))
    elif bad == 'name_year':
        y.pop()
    with pytest.raises((KeyError, ValueError)):
        calendar(years, months, quarters, symbols, y, q)


def test_finance():
    check = Compare()
    d = dict(gn='1', gi='2', b='-3', dv='-.1', fee='.001', net='-.101',
             rf='.01', xs='-.111', u='2')
    flows(d, check, 'example')
    cross_totals([d]*17, d, ['net','gn','xs'], check, '17 names', scale=17)
    assert check.count == 6
    for extra in ({'fee':'0.002'}, {'u':'-2'}, {'rf':'0'}, {'b':'T'}):
        with pytest.raises(ValueError):
            flows({**d, **extra}, check, 'tampered')


def test_shared():
    panel_check(7,8,10,5,0,'same date, different time')
    for bad in ((7,8,10,4,0),(7,8,10,5,6),(7,8,10,8,0)):
        with pytest.raises(ValueError):
            panel_check(*bad, 'bad')


@pytest.mark.parametrize('bad', [None, '', inf, 'null', 'NA', 'NaN', False])
def test_bad_numbers(bad):
    with pytest.raises(ValueError):
        number(bad)
    with pytest.raises(ValueError):
        flag(bad)
