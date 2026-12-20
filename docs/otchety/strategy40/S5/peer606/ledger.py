"""Reconcile period money, annual signs, W cuts and overlap keys from S6-06 aggregates."""
from itertools import product
from math import fsum

from .charges import TERMS
from .invariants import natural, require, same_keys, sign
from .periods import flows, number, calendar, cross_totals
from .selection import optional
from .universe import (BOOKS, YEARS, PART, RANKS, SOURCES, NUMERIC, ALL, UNORDERED,
                       FIELDS, CUTS)
from .verify_grids import pair_numbers, pair_keys

MONEY = (*TERMS, 'u')
FULL = (*MONEY, 'exp','buy','sell')
YEARS_ALL = tuple(y for years in YEARS.values() for y in years)


def periods(d, tickers, check):
    by_book = {}
    years, months, quarters, totals = {}, {}, {}, {}
    for key, row in d['days'].items():
        p,field,text = key
        flows(row,check,('days',key))
        by_book.setdefault(p,{}).setdefault(field,{})[text] = row
    same_keys(by_book,BOOKS,'days')
    for p, fields in by_book.items():
        one, = fields['all'].values()
        totals[p,'R'] = one
        same_keys(fields['part'],PART,(p,'part'))
        for part in PART:
            totals[p,part] = fields['part'][part]
        years[p] = set(map(natural,fields['year']))
        months[p] = set(fields['period'])
        quarters[p] = set(fields['quarter'])
        for name in ('year','quarter','period','part','t','month'):
            cross_totals(fields[name].values(),one,MONEY,check,('days',p,name))
    nperiods = calendar(years,months,quarters,tickers,d['ticker_year'],d['ticker_quarter'])
    for field in ('year','quarter'):
        table = d['ticker_'+field]
        for (i,t,period), row in table.items():
            require(row['p']==BOOKS[i], 'ticker key', i,t,period)
            flows(row,check,('ticker_'+field,i,t,period))
        for i,p in enumerate(BOOKS):
            for text, value in by_book[p][field].items():
                key = natural(text) if field=='year' else text
                rows = [table[i,t,key] for t in tickers]
                cross_totals(rows,value,FULL,check,(p,field,text))
    same_keys(d['C'],product(range(25),('R', *map(str,YEARS_ALL))),'annual C')
    for (i, label), row in d['C'].items():
        key = BOOKS[i],label
        target = totals[key] if label=='R' else by_book[BOOKS[i]]['year'][label]
        for k in ('net','fee','u','rf','xs'):
            check.close(number(row[k]),number(target[k]),(key,k))
        fee = number(row['fee'])
        check.close(number(row['gross']),number(row['net'])+fee,(key,'gross'))
        u = number(row['u'])
        limit = (number(row['xs'])+fee)/u if u else None
        check.optional(optional(number,row['limit']),limit,(key,'limit'))
    return totals,nperiods


def cuts(d, totals, check):
    for (i,rank),row in d['S'].items():
        positive, top, kept = (number(row[f]) for f in ('positive','top','k'))
        check.close(top+kept,number(totals[BOOKS[i],'R']['net']),('S',i,rank))
        check.optional(optional(number,row['share']), top/positive if positive>0 else None,
                       ('S',i,rank,'share'))
        require(natural(row['open_removed'])<=natural(row['open'])<=natural(row['n']),
                'uncensored or open', i,rank)
        require(natural(row['open_removed'])<=natural(row['removed'])<=natural(row['n']),
                'removed count',i,rank)
    for (a,b),rank in product(NUMERIC, RANKS):
        cases = {kind:d['V'][a,b,rank,kind] for kind in SOURCES}
        both = sum(natural(r['both']) for r in cases.values())
        for i,side in ((a,'a'),(b,'b')):
            summary = d['S'][i,rank]
            key = 'V',a,b,rank,side
            count = sum(natural(r['n']) for k,r in cases.items() if k!='only_'+('b' if side=='a' else 'a'))
            removed = sum(natural(r['out_'+side]) for r in cases.values())
            require(count==natural(summary['n']),key,'n',count,summary['n'])
            require(removed+both==natural(summary['removed']),key,'removed',removed,both)
            check.close(fsum(number(r['k_'+side]) for r in cases.values()),
                        number(summary['k']),(key,'kept'))
            check.close(fsum(number(r['net_'+side]) for r in cases.values()),
                        number(totals[BOOKS[i],'R']['net']),(key,'net'))


def pair_decomposition(pairs, composition, omissions, symbols, check):
    pair_keys(pairs)
    signs_changed, counts = [], {'X':0,'K':0}
    for key,row in pairs.items():
        tests = pair_numbers(row,key,check)
        for k in ('K','net'):
            parts = [number(composition[(*key,group)][k]) for group in CUTS]
            check.close(fsum(parts)/100,number(row['delta_'+k])/100,(key,k,'composition'))
        for metric,passed in tests.items():
            s = (*key,metric)
            delta = number(row['delta_'+metric])/100
            for axis, keys in [('Y', map(str,YEARS[key[2]])),('P',symbols)]:
                vectors = [omissions[(*s,axis,v)] for v in keys]
                amounts = [number(v['effect']) for v in vectors]
                full = fsum(amounts)
                check.close(delta,full,(s,axis,'full'))
                for j,v in enumerate(vectors):
                    check.close(number(v['original']),full,(s,axis,j,'original'))
                    check.close(number(v['remainder']),fsum(amounts[:j]+amounts[j+1:]),
                                (s,axis,j,'leave'))
                if axis=='Y':
                    require(passed == (full>0), s, 'year sign', full, passed)
                    counts[metric] += int(passed)
                if sign(full) != sign(delta):
                    signs_changed.append([*s,axis,full,delta])
    return counts, signs_changed


def overlap(d, check):
    for (i,j), part in product(UNORDERED, ALL):
        row = d['O'][i,j,part]
        keys, dates, tickers = (natural(row[k]) for k in ('keys','dates','tickers'))
        require(max(dates,tickers)<=keys<=dates*tickers and tickers<=17, 'overlap',i,j,part)
        require(natural(row['loss_dates'])<=dates and natural(row['losses'])<=keys,
                'shared loss',i,j,part)
        for field in FIELDS:
            pair = d['P'][i,j,part,field]
            require(natural(pair['loss'])<=natural(pair['n']), 'calendar loss',i,j,part,field)
            if pair['corr']!='':
                require(abs(number(pair['corr']))<=1+2e-12, 'correlation',i,j,part,field)
    for i,j in UNORDERED:
        rows = [d['O'][i,j,part] for part in PART]
        cross_totals(rows,d['O'][i,j,'R'],('keys','dates','losses','loss_dates','loss_i','loss_j'),
                     check,('overlap',i,j))
