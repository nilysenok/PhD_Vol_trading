"""Calendar of the published records only. Months may be missing in a small fixture."""
from decimal import Decimal as D
from itertools import product
import re
from .charges import FIELDS,bundle,PART
from .ledger import PATHS,YEARS,ACTIVE,numeric
from .decisions import natural

SLOTS=(*FIELDS,'u','exp')


def expected(months):
    assert {m[:4] for m in months}==set(YEARS)
    assert all(re.fullmatch(r'\d{4}-(0[1-9]|1[0-2])',m) for m in months)
    return {f'{m[:4]}Q{1+(int(m[-2:])-1)//3}' for m in months}


def grid(days,syms,periods):
    labels={}
    for path,field,key in days:
        assert path in PATHS
        labels.setdefault((path,field),set()).add(key)
    ticks=labels['REF','t']
    assert len(ticks)==17
    months=labels['REF','period']
    quarters=expected(months)
    for path in PATHS:
        for field,items in [('period',months),('quarter',quarters),('year',set(YEARS)),
                            ('all',{'R'}),('t',ticks),('part',set(ACTIVE))]:
            assert labels[path,field]==items
    for table,names in ((syms,YEARS),(periods,quarters)):
        assert set(table)==set(product(map(str,range(25)),ticks,names))
        assert all(r['p']==PATHS[int(i)] for (i,t,code),r in table.items())
    return ticks,months,quarters


def totals(row,items,check):
    assert items
    for f in SLOTS:
        check.close(numeric(row[f]),sum(numeric(r[f]) for r in items),17)
    for f in ('buy','sell'):
        assert natural(row[f])==sum(natural(r[f]) for r in items)


def flow(r,check):
    val=bundle(r,check,base=17)
    u=numeric(r['u'])
    assert min(u,val['fee'],numeric(r['exp']))>=0
    check.close(u*D('0.0005'),val['fee'],17)


def calendar(data,check):
    d,y,q=[data[k] for k in ('days','ticker_year','ticker_quarter')]
    names,months,quarters=grid(d,y,q)
    for table in (d,y,q):
        for row in table.values():
            flow(row,check)
    for index,path in enumerate(PATHS):
        for field,labels,table in [('year',YEARS,y),('quarter',quarters,q)]:
            for label in sorted(labels):
                totals(d[path,field,label],[table[str(index),symbol,label] for symbol in names],check)
        for period in PART:
            z=d[path,'all','R'] if period=='R' else d[path,'part',period]
            annual=[d[path,'year',year] for year in ACTIVE.get(period,YEARS)]
            totals(z,annual,check)
            assert natural(z['dates'])==sum(natural(v['dates']) for v in annual)
            for k in FIELDS:
                check.money(numeric(z[k])/17,numeric(data['amounts'][path,period,'all']['daily_'+k]))
        for year in YEARS:
            selected=[d[path,'period',m] for m in sorted(months) if m.startswith(year)]
            totals(d[path,'year',year],selected,check)
    return names,dict(months=len(months),quarters=len(quarters),dates=natural(d['REF','all','R']['dates']))
