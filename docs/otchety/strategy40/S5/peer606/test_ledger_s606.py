from itertools import product
import pytest
from peer606.invariants import Compare
from peer606.ledger import cuts, overlap, pair_decomposition, periods
from peer606.selection import omission_keys
from peer606.universe import (BOOKS, PART, YEARS, EXTRA, ALL_PAIRS, NUMERIC, RANKS,
                              CUTS, SOURCES, full_keys)

NAMES = tuple('t'+str(i) for i in range(17))


def calendar():
    out = {'ticker_year':{},'ticker_quarter':{},'C':{},'days':{}}
    def flow(n):
        return dict(gn=n*.001,gi=0,b=0,dv=0,u=n,fee=.0005*n,net=.0005*n,rf=0,xs=n*.0005,
                    exp=n,buy=n,sell=0)
    for i,p in enumerate(BOOKS):
        for part in PART:
            out['days'][p,'part',part] = flow(len(YEARS[part])*17)
        for t in NAMES:
            out['days'][p,'t',t] = flow(7)
        for y in range(2015,2022):
            for f,m in [('year',str(y)),('quarter',str(y)+'Q1'),('period',str(y)+'-01')]:
                out['days'][p,f,m] = flow(17)
            for t in NAMES:
                out['ticker_year'][i,t,y] = dict(p=p,**flow(1))
                out['ticker_quarter'][i,t,str(y)+'Q1'] = dict(p=p,**flow(1))
        for f in ('all','month'):
            out['days'][p,f,'1'] = flow(119)
        for t in ['R',*map(str,range(2015,2022))]:
            n = 119 if t=='R' else 17
            out['C'][i,t] = dict(limit=.001,gross=.001*n,**flow(n))
    return out


def test_source_periods():
    data = calendar()
    totals, counts = periods(data,NAMES,Compare())
    assert len(totals)==75 and counts==(7,7)
    data['ticker_quarter'][24,'t0','2021Q1']['buy'] = 0
    with pytest.raises(ValueError):
        periods(data,NAMES,Compare())


def test_rank():
    totals = {(p,'R'):{'net':4} for p in BOOKS}
    s = {(i,r):dict(positive=4,top=3,k=1,open=0,open_removed=0,n=2,removed=1,share=.75)
         for i,r in product(range(25),RANKS)}
    v = {}
    for pair,r,k in product(NUMERIC,RANKS,SOURCES):
        n = int(k=='same')
        v[(*pair,r,k)] = dict(n=n*2,net_a=n*4,net_b=n*4,k_a=n,k_b=n,out_a=0,out_b=0,both=n)
    cuts({'S':s,'V':v},totals,Compare())
    v[(*NUMERIC[-1],1,'same')]['out_a']=1
    with pytest.raises(ValueError):
        cuts({'S':s,'V':v},totals,Compare())


def test_risk():
    keys = full_keys()
    d = {'P':{k:dict(n=2,loss=0,corr='') for k in keys['P']},
         'O':{k:dict(keys=0,dates=0,losses=0,tickers=0,loss_dates=0,loss_i=0,loss_j=0)
              for k in keys['O']}}
    overlap(d,Compare())
    d['O'][0,1,'R']['keys']=1
    with pytest.raises(ValueError):
        overlap(d,Compare())


def test_noise():
    raw = {'delta_'+k:0 for k in ('K','X','net')}
    raw.update({k+s:0 for k in ('K','X','net') for s in ('_a','_b')})
    grid = {k+'_'+g+'_'+m:'' for k in ('K','X') for g in ('B4','B7') for m in ('n','nmax')}
    pairs = {(*p,r):dict(**raw,**grid,pass_X='' if p in EXTRA else 'False',
                         pass_K='' if p in EXTRA else 'False') for p,r in product(ALL_PAIRS,PART)}
    comp = {(*p,k):dict(net=0,K=0) for p,k in product(pairs,CUTS)}
    omit = {k:dict(effect=0,original=0,remainder=0) for k in omission_keys(NAMES)}
    pairs['A','T','R1']['delta_X']=1e-14
    counts, changed = pair_decomposition(pairs,comp,omit,NAMES,Compare())
    assert counts=={'X':0,'K':0} and len(changed)==2
    pairs['A','T','R1']['pass_X']='True'
    with pytest.raises(ValueError):
        pair_decomposition(pairs,comp,omit,NAMES,Compare())
