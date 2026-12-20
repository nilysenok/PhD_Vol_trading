"""Accounting checks in portfolio fractions for S6-06, only supplied aggregates."""
from itertools import product
from math import fsum

from .invariants import Money, natural, require, to_tie
from .periods import number, cross_totals
from .selection import optional
from .universe import ALL, BOOKS, DAY, JOINT, PART

TERMS = ('gn','gi','b','dv','fee','rf','net','xs')
KINDS = ('all','DAY','NIGHT','prompt')


def contribution(row, prefix='', suffix=''):
    terms = {k:number(row[prefix+k+suffix]) for k in TERMS}
    return Money(fsum(terms[k] for k in TERMS[:4]), terms['fee'],terms['net'],terms['rf'],terms['xs'])


def check_trade(row, check, key):
    """Use entry-part amounts here, not calendar amounts carried from the previous part."""
    core = contribution(row)
    n, sides, closed = map(natural,(row['buys'], row['sides'], row['closed']))
    require(sides==n+closed, key, 'actual sides', n,sides,closed)
    unit, fee, load, hurdle = core.units(n,closed,check,key)
    limit = (core.gross-core.load)*170000/sides if sides else None
    for name,value in [('unit',unit), ('paid',fee), ('hurdle',hurdle), ('breakeven',limit)]:
        check.optional(optional(number,row[name]),value,(key,name))
    for add in (1,5):
        check.close(number(row[f'stress{add}']),core.excess-add*sides/170000,(key,'stress',add))
    return {'buys':n,'closed':closed,'unit':unit,'cost':fee,'load':load,'hurdle':hurdle,
            'limit':limit,'net_bp':unit-fee if n else None,'net_pp':100*core.net,
            'xs_pp':100*core.excess}


def verify_amounts(rows, check):
    tracked = {}
    for key, row in rows.items():
        p, part, group = key
        data = check_trade(row, check, key)
        if p in DAY and group=='NIGHT' or p=='REF' and group in ('DAY','prompt'):
            require(data['buys']==0,key,'impossible session')
        if group=='prompt':
            require(data['closed']==data['buys']<=natural(rows[p,part,'DAY']['buys']),
                    key,'prompt exits')
        if group=='DAY' and p.removeprefix('E_') in ('A','B','C'):
            tracked['/'.join(key[:2])] = data
    # Totals across entry periods contain no invented sale at an intermediate boundary.
    for p, group in product(BOOKS,KINDS):
        children = [rows[p,part,group] for part in PART]
        cross_totals(children,rows[p,'R',group],(*TERMS,'buys','sides','closed'),
                     check,(p,group,'R'))
    for p, part in product(BOOKS,ALL):
        children = [rows[p,part,k] for k in ('DAY','NIGHT')]
        cross_totals(children,rows[p,part,'all'],(*TERMS,'buys','sides','closed'),
                     check,(p,part,'both sessions'))
    return tracked


def verify_evening(evening, rows, check):
    result = {}
    for p, part in product(JOINT,ALL):
        key = p,part
        e = evening[key]
        day_buys = natural(e['day_buys'])
        require(day_buys==natural(rows[p,part,'DAY']['buys']), key,'day count')
        for k in TERMS:
            day = number(e[k+'_day'])
            night = number(e[k+'_night'])
            delta = number(e[k+'_delta'])
            ref = number(rows['REF',part,'all']['daily_'+k])
            total = number(rows[p,part,'all']['daily_'+k])
            check.close(day+night,delta,(key,k,'day and change of night'))
            check.close(total-ref,delta,(key,k,'full'))
        for k in ('net','xs'):
            required = to_tie(number(e[k+'_delta']),day_buys)
            check.optional(optional(number,e['add_'+k]), required,(key,'tie',k))
        if p[2:] in ('A','B','C'):
            result[p+'/'+part] = {k:number(e[k])*100 for k in
                ('net_day','net_night','net_delta','xs_delta','fee_delta','rf_delta')}
            result[p+'/'+part].update(buys=day_buys,
                                        add_net=optional(number,e['add_net']),
                                        add_xs=optional(number,e['add_xs']))
    return result


def compare_days(amounts, by_part, check):
    for p,part in product(BOOKS,ALL):
        row = amounts[p,part,'all']
        target = by_part[p,part]
        for k in TERMS:
            check.close(number(row['daily_'+k]), number(target[k])/17, (p,part,k,'calendar'))
        if part=='R':
            for k in TERMS:
                check.close(number(row[k]),number(row['daily_'+k]),(p,k,'full carry'))
