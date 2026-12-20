"""Global K by date of entry and W5 deductions on the valuation clock."""
import math
from collections import defaultdict
from fractions import Fraction
from itertools import product

import numpy as np
import pandas as pd

from capital05_audit import portfolio
from r05_adapter import PAPERS, TRADE, END, require

YEARS = tuple(range(2015,2022))
BOUND = pd.Timestamp('2019-01-01')
SCALE = 10**12
SIZE = 17


def near(a,b):
    require(abs(a-b)<=2.e-12,'numeric disagreement')


def ranks(tables):
    days = tables['dni']
    trades = tables['trades']
    dates = days.groupby('ticker').den.max().to_dict()
    order = sorted(trades.itertuples(),key=lambda z:(-z.rezultat,z.vhod,z.ticker))
    require(len(order)==len(tables['best5_ranking']) and
            len({(t.ticker,t.vhod) for t in order})==len(order),'trade ranks')
    n = min(len(order),max(1,round(.05*len(order))))
    selected = tables['best5_selected']
    require(len(selected)==n,'best count')
    target = defaultdict(list)
    by_entry,withdrawn = [[],[]],[[],[]]
    cross,open_count = 0,0
    for i,(t,p) in enumerate(zip(order,tables['best5_ranking'].itertuples())):
        require(t.ticker==p.ticker and t.vhod==p.vhod and p.rank==i+1 and p.removed==(i<n),
                'ordering')
        near(t.rezultat,p.rezultat)
        row = int(t.vhod>=BOUND)
        by_entry[row].append(float(t.rezultat))
        open_count += int(pd.isna(t.vyhod))
        stamp = dates[t.ticker] if pd.isna(t.vyhod) else t.vyhod.normalize()
        cross += int(row==0 and stamp>=BOUND)
        if i<n:
            chosen = selected.iloc[i]
            require(chosen.ticker==t.ticker and chosen.vhod==t.vhod and chosen.deduction_day==stamp,
                    'deduction time')
            withdrawn[row].append(float(t.rezultat))
            target[t.ticker,stamp].append(float(t.rezultat))
    reduced = tables['best5_reduced_days']
    require(len(reduced)==len(days) and not days.duplicated(['ticker','den']).any(),'reduced length')
    original = days.set_index(['ticker','den']).net
    adjusted = reduced.set_index(['ticker','den']).net
    require(original.index.equals(adjusted.index) and set(target)<=set(original.index),'days')
    expected = original.copy()
    for key,amounts in target.items():
        expected.at[key] -= math.fsum(amounts)
    np.testing.assert_allclose(expected,adjusted,rtol=0.,atol=2e-12)
    residual = [(math.fsum(b)-math.fsum(w))/SIZE for b,w in zip(by_entry,withdrawn)]
    rank = tables['best5_ranking']
    for i in range(2):
        subset = rank.loc[(rank.vhod>=BOUND)==bool(i)]
        near(residual[i],math.fsum(subset.loc[~subset.removed,'rezultat'])/SIZE)
    near(math.fsum(residual),math.fsum(adjusted)/SIZE)
    return dict(k=residual,cross=cross,censored=open_count,removed=n)


def reconcile(tables):
    rp = portfolio(tables)
    days = tables['dni']
    fact = days.loc[(days.den>=TRADE)&(days.den<=END)]
    require(not fact.duplicated(['ticker','den']).any() and set(fact.ticker)==set(PAPERS),'days')
    dates = pd.DatetimeIndex(sorted(fact.den.unique()))
    require(dates.equals(rp.index) and set(dates.year)==set(YEARS),'calendar')
    gaps = np.r_[1,np.diff(dates.values).astype('timedelta64[D]').astype(int)]
    rf = tables['rate'].set_index('date').rate.reindex(dates)*gaps/365
    x = fact.assign(x=fact.net-fact.eksp*fact.den.map(rf))
    require(np.isfinite(x.x).all(),'invalid X')
    by_date = x.groupby('den').x.sum()/SIZE
    np.testing.assert_allclose(by_date,rp.excess,rtol=0.,atol=2e-12)
    annual = [math.fsum(rp.r[rp.index.year==year]) for year in YEARS]
    counts = [int((rp.index.year==year).sum()) for year in YEARS]
    flow = []
    for i in (0,1):
        segment = x.loc[(x.den>=BOUND)==bool(i)]
        net = math.fsum(segment.net)/SIZE
        xs = math.fsum(segment.x)/SIZE
        near(net,math.fsum(rp.r[(rp.index>=BOUND)==bool(i)]))
        near(xs,math.fsum(rp.excess[(rp.index>=BOUND)==bool(i)]))
        flow.append(dict(net=net,x=xs,fee=math.fsum(segment.komissiya)/SIZE))
    return dict(ranks(tables),annual=annual,counts=counts,flow=flow)


def family(deltas,counts,coarse=False):
    """Integer numerator comparison checked against a separate fraction calculation."""
    require(len(deltas)==3 and len(counts)==7 and min(counts)>0,'incomplete family')
    den=[sum(counts[:4]),sum(counts[4:])]
    terms = [[round(SCALE*t) for t in delta] for delta in deltas]
    require(all(len(row)==7 for row in terms),'calendar')
    groups = [0,0,1,1,2,2,3] if coarse else list(range(7))
    m = max(groups)+1
    def evaluate(mask):
        sign = [1-2*((mask>>ix)&1) for ix in groups]
        answer = []
        for row in terms:
            y = [s*t for s,t in zip(sign,row)]
            answer.append(min(sum(y[:4])*den[1],sum(y[4:])*den[0]))
        return answer
    stats = [evaluate(mask) for mask in range(2**m)]
    fixed = stats[0]
    n = [sum(x[i]>=fixed[i] for x in stats) for i in range(3)]
    joint = [sum(max(x)>=bound for x in stats) for bound in fixed]
    bins = [[sum(row[j] for j in range(7) if groups[j]==k) for k in range(m)] for row in terms]
    split = 2 if coarse else 4
    def value(row):
        return min(Fraction(sum(row[:split]),den[0]),Fraction(sum(row[split:]),den[1]))
    obs = [value(r) for r in bins]
    check,peer = [0]*3,[0]*3
    for signs in product([-1,1],repeat=m):
        alt = [value([u*v for u,v in zip(row,signs)]) for row in bins]
        for j in range(3):
            check[j] += int(alt[j]>=obs[j])
            peer[j] += int(max(alt)>=obs[j])
    require(n==check and joint==peer and
            all(v*den[0]*den[1]==w for v,w in zip(obs,fixed)),'common signs')
    return dict(masks=2**m,n=n,nmax=joint,observed=[float(v/SCALE) for v in obs])
