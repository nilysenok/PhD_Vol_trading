"""Reconcile partitions of observed decisions, never synthesize orders or dates."""
from collections import defaultdict
from decimal import Decimal as D
from .ledger import integer,numeric,timing,PATHS,PARTS

BASE=dict(R1=17731,R2=13311)
COUNTS='n allowed selected filled unclosed late changed zero_v same_open wait_n paid_wait_n'.split()
LOGS='wait paid_wait gap exit_gap'.split()
NONADDITIVE='dates symbols fill_dates fill_names'.split()
EXTRA=dict(A='upper inside straddle',B='same_high raised_low',C='mixed ordered finish')
AXES=('n','dates','papers')


def natural(v):
    n=integer(v)
    assert n>=0
    return n


def aggregate(row,items):
    assert items
    for field in COUNTS:
        assert natural(row[field])==sum(natural(item[field]) for item in items)
    for field in LOGS:
        assert abs(numeric(row[field])-sum(numeric(item[field]) for item in items))<=D('2e-12')
    for field in NONADDITIVE:
        data=[natural(item[field]) for item in items]
        assert max(data)<=natural(row[field])<=sum(data)


def checks(data):
    projections={}
    for axis,idx in [('state',3),('time',5)]:
        cells=defaultdict(list)
        for key,row in data['execution'].items():
            cells[(*key[:3],key[idx])].append(row)
        assert set(cells)==set(data[axis])
        all_rows=defaultdict(list)
        for ((path,session,part,status),r) in data[axis].items():
            aggregate(r,cells[path,session,part,status])
            all_rows[path,part,session].append(r)
        assert set(all_rows)==timing()
        projections[axis]={k:{f:sum(natural(r[f]) for r in v) for f in COUNTS}
                           for k,v in all_rows.items()}
    assert projections['state']==projections['time']
    totals=projections['time']
    assert all(v['n']==BASE[k[1]] for k,v in totals.items())
    return totals


def stages(path):
    tag=path.removeprefix('E_')
    return ('all','own','ready','Q',*EXTRA.get(tag,'rule').split(),
            'right','free','submitted','buy','sold','prompt')


def rates(row,start,prior):
    values=tuple(natural(row[k]) for k in AXES)
    n,dates,papers=values
    assert max(dates,papers)<=n<=dates*papers
    for i,k in enumerate(AXES):
        assert values[i]<=prior[i]
        for tag,den in [('share',prior[i]),('base',start[i])]:
            ratio=row[tag+'_'+k]
            if not den:
                assert ratio==''
            else:
                assert abs(numeric(ratio)-D(values[i])/den)<D('2e-12')
    return values


def funnel(index):
    keys={(path,p,s) for path in PATHS[1:] for p in PARTS for s in stages(path)}
    assert len(keys)==548 and keys==set(index)
    counts={}
    for path in PATHS[1:]:
        for part in PARTS:
            n=BASE[part]
            start=prev=(n,n//17,17)
            for k in stages(path):
                q=index[path,part,k]
                prev=rates(q,start,prev)
                if k=='all':
                    assert start==prev
                counts[path,part,k]=prev
    return counts
