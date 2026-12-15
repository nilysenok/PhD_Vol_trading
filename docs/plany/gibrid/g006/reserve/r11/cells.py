"""R11. All unweighted loss sums are integer intervals in units of 2**-bits."""
from collections import defaultdict, Counter
from datetime import date, timedelta
from fractions import Fraction as Q
import hashlib

from certified import Grid, Refine, extreme, stress

ZERO=(0,0)
TOL=Q(1,10**12)
TARGET=Q(31,100)


def plus(a,b):
    return a[0]+b[0],a[1]+b[1]


def minus(a,b):
    return a[0]-b[1],a[1]-b[0]


def mul(a,q):
    assert q>0
    return a[0]*q,a[1]*q


def overlap(a,b):
    assert max(a[0],b[0])<=min(a[1],b[1]),(a,b)


def leq(a,b):
    assert a[0]<=b[1],(a,b)


def precise(a):
    assert a[0]<=a[1]
    if a[1]-a[0]>TOL:
        raise Refine('width')


def calendar(origin):
    if origin.year!=2019:
        raise ValueError('only 2019 forecast dates')
    q=(origin.month-1)//3+1
    begin=date(2019,3*q-2,1)
    end=date(2020,1,1) if q==4 else date(2019,3*q+1,1)
    cut=begin+timedelta(days=(end-begin).days//2)
    return q,cut


def grouping(rows,mode):
    result=defaultdict(list)
    for k,(t,d) in enumerate(rows):
        if not d>t:
            raise ValueError('target must follow origin')
        if mode=='D':
            key=d.isoformat()
        elif mode=='M':
            key=t.isoformat()[:7]
        else:
            raise ValueError(mode)
        result[key].append(k)
    return dict(sorted(result.items()))


def subset(losses,indices):
    if len(indices)==1:
        return losses[indices[0]]
    return tuple(tuple(map(sum,zip(*(losses[i][b] for i in indices)))) for b in (0,1))


def rest(sums,part):
    # The same outward-rounded units occur in both sums, so subtract like ends.
    return tuple(tuple(x-y for x,y in zip(a,b)) for a,b in zip(sums,part))


def at(sums,j):
    return sums[0][j],sums[1][j]


def exclude(mode,dates,y,f,losses,totals,hstar):
    base=hstar['cost']
    jstar=hstar['indices'][0]
    folds=[]
    agg={k:ZERO for k in ('Dminus','D0','Dplus','P','R')}
    telescoped=ZERO
    for key,idx in grouping(dates,mode).items():
        removed=set(idx)
        other=[k for k in range(len(dates)) if k not in removed]
        sf=subset(losses,idx)
        st=rest(totals,sf)
        train=extreme(st,other,y,f)
        tied=train['indices']
        j=tied[0]
        best=extreme(sf,idx,y,f,tied)
        worst=extreme(sf,idx,y,f,tied,largest=True)
        dt=minus(base,train['cost'])
        p=minus(at(st,jstar),train['cost'])
        r=minus(at(totals,j),base)
        center=at(sf,j)
        overlap(center,plus(dt,r))
        overlap(dt,plus(at(sf,jstar),p))
        leq(ZERO,p);leq(ZERO,r)
        leq(dt,best['cost']);leq(best['cost'],center);leq(center,worst['cost'])
        telescoped=plus(telescoped,dt)
        parts=dict(Dminus=best['cost'],D0=center,Dplus=worst['cost'],P=p,R=r)
        for k in parts:
            agg[k]=plus(agg[k],parts[k])
        folds.append(dict(key=key,F=idx,nT=len(other),empty=not other,train=train,best=best,
                          worst=worst,j=j,parts=parts,dt=dt))
    overlap(telescoped,plus(base,agg['P']))
    overlap(minus(agg['D0'],base),plus(agg['P'],agg['R']))
    leq(base,telescoped);leq(telescoped,agg['Dminus'])
    return dict(folds=folds,raw=agg)


def _cell(info,bits):
    ticker,q,n_i,total_names,dates,y,f=info
    grid=Grid(bits)
    assert len(dates)==len(f)==len(y)>0
    _,cut=calendar(dates[0][0])
    assert all(calendar(t)==(q,cut) for t,d in dates)
    A=[k for k,(t,d) in enumerate(dates) if t<cut]
    B=[k for k,(t,d) in enumerate(dates) if t>=cut]
    if not A or not B:
        raise ValueError('no half support')
    losses=[grid.row(t,row) for t,row in zip(y,f)]
    fingerprint=hashlib.sha256()
    for row in losses:
        fingerprint.update((str(row)+'\n').encode())
    all_rows=list(range(len(y)))
    totals=subset(losses,all_rows)
    hstar=extreme(totals,all_rows,y,f)
    sides=[subset(losses,u) for u in (A,B)]
    assert rest(totals,sides[0])==sides[1]
    sa,sb=[extreme(s,u,y,f) for s,u in zip(sides,(A,B))]
    half=stress(*sides,len(A),len(B),bits)
    joint=sorted(set(sa['indices']).intersection(sb['indices']))
    half.update(A=A,B=B,starA=sa,starB=sb,joint=joint,cut=cut.isoformat())
    gap=minus(hstar['cost'],plus(sa['cost'],sb['cost']))
    gap=mul(gap,Q(1,len(y)*grid.scale))
    half['gap']=gap
    leq(ZERO,gap);leq(gap,half['rho']);leq(half['rho'],half['delta'])
    leq(half['delta'],mul(half['rho'],2))
    if joint:
        overlap(ZERO,half['delta'])
    precise(half['rho']);precise(half['delta'])
    result=dict(ticker=ticker,quarter=q,n=len(y),n_i=n_i,names=total_names,
                bits=bits,rows=[[t.isoformat(),d.isoformat()] for t,d in dates],
                digest=fingerprint.hexdigest(),star=hstar,H=half)
    for mode in ('D','M'):
        result[mode]=exclude(mode,dates,y,f,losses,totals,hstar)
    return result


def cell(info):
    bits=96
    while True:
        try:
            return _cell(info,bits)
        except Refine as e:
            print('refine cell',info[:2],bits,str(e),flush=True)
            bits*=2


def tasks(keys,y,f):
    grouped=defaultdict(list)
    if len(set((i,t) for i,t,d in keys))!=len(keys):
        raise ValueError('duplicate key')
    if not len(keys)==len(y)==len(f)>0 or not len(f[0]) or len(set(map(len,f)))!=1:
        raise ValueError('unmatched lengths')
    sizes=Counter(i for i,t,d in keys)
    for k,(i,t,d) in enumerate(keys):
        grouped[(i,calendar(t)[0])].append(k)
    for (i,q),idx in sorted(grouped.items()):
        idx.sort(key=lambda k:keys[k])
        yield (i,q,sizes[i],len(sizes),[keys[k][1:] for k in idx],
               [float(y[k]) for k in idx],[list(map(float,f[k])) for k in idx])


def combine(cells):
    agg=defaultdict(lambda:ZERO)
    total=Q(0)
    for h in cells:
        mass=Q(h['n'],h['n_i']*h['names'])
        total+=mass
        unit=Q(1,h['n_i']*h['names']*(1<<h['bits']))
        agg['C_H']=plus(agg['C_H'],mul(h['star']['cost'],unit))
        for mode in ('D','M'):
            for k,raw in h[mode]['raw'].items():
                name='R11'+mode+'_'+k
                agg[name]=plus(agg[name],mul(raw,unit))
        for k in ('rho','delta'):
            name='R11H_'+k
            agg[name]=plus(agg[name],mul(h['H'][k],mass))
    assert total==1 and len(agg)==13
    for v in agg.values():
        precise(v)
    for mode in ('R11D_','R11M_'):
        leq(agg['C_H'],agg[mode+'Dminus'])
        leq(agg[mode+'Dminus'],agg[mode+'D0'])
        leq(agg[mode+'D0'],agg[mode+'Dplus'])
        overlap(minus(agg[mode+'D0'],agg['C_H']),plus(agg[mode+'P'],agg[mode+'R']))
    return dict(agg)
