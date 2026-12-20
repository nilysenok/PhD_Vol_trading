"""Annual decomposition and joint deletions on six pinned aggregate tables, no new trades."""
from collections import Counter
import csv
from fractions import Fraction as Q
from io import StringIO
from itertools import product

from audit_c131 import HERE, demand, lines, read
from audit_removals504 import PIN as P504, HOME as R504
from audit_retry505 import PUBLIC as P505, HOME as R505, NAMES
from audit_s504_totals import table
from audit_sale604 import STUDY, SUMMARY

YEARS = tuple(str(v) for v in range(2015,2022))
PARTS = dict(R1=YEARS[:4], R2=YEARS[4:])
BOOKS = ('E_A','E_B','E_C')
EPS = Q(2,10**12)


def source(root,pin,unit):
    if unit==17:
        path=root/'summary01.jsonl'
    else:
        path=root.with_suffix('.jsonl')
    log=lines(read(path,pin))
    demand(log[0]['event']=='START' and log[-1]['event']=='SUCCESS','signed release')
    def data(name):
        spec=log[-1]['files'][name]
        if unit==1:
            return table(root,name,spec)[0]
        raw=read(root/'tables'/(name+'.csv'),spec['sha'])
        return list(csv.DictReader(StringIO(raw.decode())))
    return data('ticker_year'),data('slices' if unit==1 else 'days')


def prepare(root,pin,unit,reference,buys):
    year_table,totals=source(root,pin,unit)
    names=(reference,*BOOKS)
    def name(r):
        return r['book' if unit==1 else 'p']
    def amount(r,k):
        return Q(str(r[k]))/unit
    selected=[r for r in year_table if name(r) in names]
    grid={(name(r),str(r['year']),r['t']):amount(r,'net') for r in selected}
    demand(len(grid)==len(selected) and set(grid)==set(product(names,YEARS,NAMES)),'119 cells per book')
    index={}
    for row in totals:
        label=row['label' if unit==1 else 'key']
        kind=row['group' if unit==1 else 'field']
        if name(row) not in names or kind not in ('year','part','total' if unit==1 else 'all'):
            continue
        key=(name(row),str(label))
        demand(key not in index,'duplicated interval')
        index[key]=row
    periods={'R':YEARS,**PARTS,**{y:[y] for y in YEARS}}
    demand(set(index)==set(product(names,periods)),'intervals')
    demand(Q(str(index[reference,'R']['buy']))==buys,'evening count')
    fees={}
    for (book,part),entry in index.items():
        total=sum(grid[book,y,t] for y,t in product(periods[part],NAMES))
        demand(abs(total-amount(entry,'net'))<EPS,'published money')
        if part in YEARS:
            fees[book,part]=amount(entry,'fee')
    return grid,fees


def delete(delta,years,names):
    """Remove a date block and an instrument without counting their overlap twice."""
    demand(set(delta)==set(product(years,names)),'complete grid')
    annual={y:sum(delta[y,t] for t in names) for y in years}
    asset={t:sum(delta[y,t] for y in years) for t in names}
    full=sum(annual.values())
    demand(full==sum(asset.values()),'cross-foot')
    exclusions={}
    for y,t in product(years,names):
        algebra=full-annual[y]-asset[t]+delta[y,t]
        kept=sum(v for (s,k),v in delta.items() if s!=y and k!=t)
        demand(kept==algebra,'joint exclusion')
        exclusions[y,t]=kept
    return full,annual,asset,exclusions


def compare(grid,fees,ref,book,years):
    delta={(y,t):grid[book,y,t]-grid[ref,y,t] for y,t in product(years,NAMES)}
    full,annual,asset,joint=delete(delta,years,NAMES)
    gross={y:v+fees[book,y]-fees[ref,y] for y,v in annual.items()}
    return dict(net=full,gross=sum(gross.values()),gross_years=sum(v>0 for v in gross.values()),
                negative_years=sum(v<0 for v in annual.values()),least_loss=max(annual.values()),
                assets=sum(v>0 for v in asset.values()),negative_pairs=sum(v<0 for v in joint.values()),
                total=len(joint),best=max(joint.values()))


def printed(rows):
    seen=set()
    for line in (HERE/'TRIPLE03_AUDIT.md').read_text().splitlines():
        if not line.startswith('| С'):
            continue
        label,name,*values,names=[s.strip() for s in line.split('|')[1:-1]]
        key=label[1:].replace('‑','')
        a,b=[rows[key,name,p] for p in PARTS]
        want=[round(100*float(r[k]),5) for r in (a,b) for k in ('net','best')]
        demand([float(v.replace('−','-').replace(',','.')) for v in values]==want,'printed change')
        demand(names==str(a['assets'])+' / '+str(b['assets']),'printed counts')
        demand((key,name) not in seen,'duplicate row')
        seen.add((key,name))
    demand(len(seen)==9,'summary rows')


def audit():
    sources={'504':(R504/'published504_R_01',P504,1,'E_REF',973),
             '604':(STUDY,SUMMARY,17,'REF',844),
             '505':(R505/'published505_R_01',P505,1,'E_REF',973)}
    evening={}
    rows={}
    for label,args in sources.items():
        grid,fees=prepare(*args)
        ref=args[-2]
        evening[label]=[grid[ref,y,t] for y,t in product(YEARS,NAMES)]
        for book,(part,years) in product(BOOKS,PARTS.items()):
            rows[label,book,part]=compare(grid,fees,ref,book,years)
    demand(all(abs(x-y)<EPS for x,y in zip(evening['504'],evening['505'])),'common S5 reference')
    return rows


if __name__=='__main__':
    rows=audit()
    printed(rows)
    counts=Counter()
    for (label,book,p),r in rows.items():
        for key in ('negative_years','negative_pairs','total','gross_years'):
            counts[key]+=r[key]
        print(label,book,p,*[round(100*float(r[k]),5) for k in ('net','best','gross')],
              r['gross_years'],r['assets'])
    print(counts)
    print('Highest single-year change, pp',float(max(r['least_loss'] for r in rows.values()))*100)
