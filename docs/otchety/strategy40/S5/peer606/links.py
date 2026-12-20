"""Accounting by cohort, by official calendar and by abandoned evenings."""
from collections import Counter, defaultdict
from itertools import product
from math import fsum

from .charges import TERMS, check_trade
from .invariants import natural, require
from .periods import number, cross_totals
from .universe import BOOKS, JOINT, PART, ALL, MORNING, DAY

CASES = ('common','failed_day','sold_day','held_day','chain_loss','chain_gain',
         'order_only','no_trade')


def replacement(d, check):
    summary = {}
    groups = defaultdict(list)
    for (p,part,case,status),row in d['replacement'].items():
        require(p in JOINT and part in PART and case in CASES,'night group',p,part,case,status)
        n = natural(row['n'])
        delta = number(row['net'])-number(row['ref'])
        groups[p,case].append((n,delta))
    for p in JOINT:
        counts = {c:sum(n for n,v in groups[p,c]) for c in CASES}
        values = {c:fsum(v for n,v in groups[p,c]) for c in CASES}
        base = d['amounts']['REF','R','NIGHT']
        new = d['amounts'][p,'R','NIGHT']
        old_n = sum(counts[c] for c in ('common','failed_day','sold_day','held_day','chain_loss'))
        require(old_n==natural(base['buys']),p,'old night count',old_n,base['buys'])
        require(counts['common']+counts['chain_gain']==natural(new['buys']),p,'new night count')
        check.close(fsum(values.values()),number(new['net'])-number(base['net']), (p,'night entries'))
        check.close(fsum(values.values()), number(d['evening'][p,'R']['net_night']),
                    (p,'night calendar'))
        summary[p] = dict(count=counts,delta_pp={k:100*v for k,v in values.items()})
    return summary


def sales(d,check):
    rows = defaultdict(list)
    totals = Counter()
    for (p,r,t),v in d['sales'].items():
        require(p in (*DAY,*JOINT) and r in PART and
                t in ('prompt','before_1750','from_1750','next','censored'),p,r,t)
        n = natural(v['buys'])
        require(n>0 and natural(v['closed'])==(0 if t=='censored' else n),p,r,t,'exit count')
        check_trade(v,check,(p,r,t))
        rows[p,r].append(v)
        if r in PART:
            totals[t]+=n
        if t=='prompt':
            other = d['amounts'][p,r,'prompt']
            cross_totals([v],other,(*TERMS,'buys','sides','closed'),check,('prompt',p,r))
    for p,r in product((*DAY,*JOINT),PART):
        group = rows[p,r]
        cross_totals(group,d['amounts'][p,r,'DAY'],(*TERMS,'buys','sides','closed'),
                     check,('sold',p,r))
    return dict(totals)


def daily_checks(d,totals,check):
    for (a,b,part),v in d['pairs'].items():
        for k,term in [('X','xs'),('net','net')]:
            diff = (number(totals[a,part][term])-number(totals[b,part][term]))/17
            check.close(diff,number(v['delta_'+k])/100,(a,b,part,k,'accrual'))
        if b=='REF':
            e = d['evening'][a,part]
            check.close(number(e['net_delta']),number(v['delta_net'])/100,(a,part,'vs_REF'))
    for table in ('hours','trades'):
        for key,row in d[table].items():
            require(key[0] in BOOKS and natural(row['n'])>=0,table,key)
            gross = (fsum(number(row[k]) for k in ('gn','gi','b','dv')) if table=='hours'
                     else number(row['gross']))
            check.close(gross-number(row['fee']),number(row['net']),(table,key,'fee'))
    for key,row in d['quantiles'].items():
        require(key[:3] in d['trades'], 'cohort quantiles',key)
        if row['median']!='':
            require(number(row['q10'])<=number(row['median'])<=number(row['q90']),
                    'quantile order',key)
    for key,row in d['morning'].items():
        require(key[:2] in MORNING and key[2] in PART, 'morning',key)
        require(natural(row['dates'])<=natural(row['n']) and natural(row['papers'])<=17,
                'morning count',key)
    for key,r in d['price'].items():
        require(natural(r['positive'])<=natural(r['n']),key,'price sign')
    for key,r in d['reservation'].items():
        require(natural(r['negative'])<=natural(r['requests']),key,'reservations')
