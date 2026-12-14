"""Display only pre-registered J,L,P slices of the two verified A publications."""
import argparse
from datetime import date
import io
from itertools import combinations
import json
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import revision_market_verify as verification

FIELDS = 'net xs gn gi b dv fee common overlap'.split()
PARTS = ('R','R1','R2')
require = verification.require
tie = verification.tie


def fmt(x):
    return 'NA' if pd.isna(x) else f'{x:.10g}'


def days(start,end,indices):
    return (date.fromisoformat(end)-date.fromisoformat(start)).days,indices[end]-indices[start]


def drawdowns(frame,dd,stream):
    net = frame.pivot(index='d',columns='t',values='net').sort_index().sort_index(axis=1)
    require(not net.isna().any().any() and len(net.columns)==len(dd)==17,'D/J width')
    idx = {d:i for i,d in enumerate(net.index)}
    losses = (net.to_numpy()<0).astype(np.int64)
    hits = losses.sum(axis=1)
    matrix = losses.T@losses
    hist = np.bincount(hits,minlength=18)
    print('HIST',*hist,file=stream)
    print('PAPERS',*net.columns,file=stream)
    for t,counts in zip(net.columns,matrix):
        print('BOTH',t,*counts,file=stream)
    sync = hits>=3
    censored_count = recovered = 0
    print('J ticker peak bottom recovery fall_days fall_n rebound_days rebound_n dd sync other',file=stream)
    for r in dd.itertuples(index=False):
        require(r.t in net and r.dd<=0,'J ticker/sign')
        tie(r.sync+r.other,r.dd,'J sum')
        amounts = [fmt(x*100) for x in (r.dd,r.sync,r.other)]
        if not r.dd:
            require(all(pd.isna(v) for v in (r.peak,r.bottom,r.recovery)) and r.sync==r.other==0,'zero DD')
            print('J',r.t,*(['NA']*7),*amounts,file=stream)
            continue
        require(r.peak in idx and r.bottom in idx and r.peak<r.bottom,'DD dates')
        censored = pd.isna(r.recovery)
        end = '2021-12-30' if censored else r.recovery
        require(end in idx and (end>r.bottom or (censored and end==r.bottom)),'recovery')
        interval = np.arange(idx[r.peak]+1,idx[r.bottom]+1)
        money = net[r.t].to_numpy()[interval]
        joint = money[sync[interval]]
        tie(math.fsum(joint),r.sync,'sync')
        tie(math.fsum(money[~sync[interval]]),r.other,'other')
        censored_count += censored
        recovered += not censored
        print('J',r.t,r.peak,r.bottom,'CENSORED' if censored else end,*days(r.peak,r.bottom,idx),
              *days(r.bottom,end,idx),*amounts,file=stream)
    # Summation before dividing, as required for J contributions.
    print('TOTAL dd sync other recovered censored zero',*[fmt(math.fsum(dd[k])*100/17)
          for k in ('dd','sync','other')],recovered,censored_count,17-censored_count-recovered,file=stream)
    return net,frame.groupby('d').exp.max().gt(0)


def pairs(panel,L,P,stream):
    require(set(panel)==set(range(12)) and len(P)==66*3*9,'P inventory')
    require(not L.duplicated(['i','j','d']).any() and L.overlap.eq(1).all(),'L inventory')
    observed = {}
    for r in L.itertuples(index=False):
        require(0<=r.i<r.j<12,'L IDs')
        observed.setdefault((r.i,r.j),set()).add(r.d)
    daily = {}
    for i,(net,active) in panel.items():
        require(net.index.equals(active.index) and net.index.equals(panel[0][0].index),'grid')
        daily[i] = {d:math.fsum(values)/17 for d,values in zip(net.index,net.to_numpy())}
    cells = P.set_index(['i','j','part','field'],verify_integrity=True)
    print('P i j part field n loss cov corr',file=stream)
    for i,j in combinations(range(12),2):
        intersect = observed.get((i,j),set())
        require(intersect<=daily[i].keys(),'L outside calendar')
        common = set(panel[i][1].index[panel[i][1]&panel[j][1]])
        for part in PARTS:
            period = [d for d in daily[i] if part=='R' or ((d<'2019-01-01')==(part=='R1'))]
            for f in FIELDS:
                row = cells.loc[(i,j,part,f)]
                selected = (intersect if f=='overlap' else common if f=='common' else None)
                used = period if selected is None else [d for d in period if d in selected]
                n = len(used)
                require(row.n==n and int(row.loss)==row.loss and 0<=row.loss<=n,'P count')
                if f in ('net','common','overlap'):
                    require(sum(daily[i][d]<0 and daily[j][d]<0 for d in used)==row.loss,'P loss')
                require((n>=2 and math.isfinite(row['cov'])) or (n<2 and pd.isna(row['cov'])),'P cov')
                require(pd.isna(row['corr']) or (n>=2 and abs(row['corr'])<=1+2e-12),'P corr')
                print('P',i,j,part,f,n,int(row.loss),fmt(row['cov']),fmt(row['corr']),file=stream)


def summarize(tables):
    out = io.StringIO()
    print('J in pp per ticker. TOTAL = sum across individual intervals /17. CENSORED through 2021-12-30.',file=out)
    print('HIST negative tickers 0..17. BOTH loss days on full calendar. Not portfolio DD.',file=out)
    print('P common=shared daily exposure, overlap=simultaneous holding. Distinct conditions.',file=out)
    print('P loss counts negative sums in indicated field. Positive fees are costs. cov in fractions squared.',file=out)
    print('Exploratory R only. Correlation does not establish a common premium or causal effect.',file=out)
    panel = {}
    for i,name in enumerate(verification.IDS):
        print('BOOK',i,name,file=out)
        panel[i] = drawdowns(tables['D'].loc[tables['D'].i==i],tables['J'].loc[tables['J'].i==i],out)
    pairs(panel,tables['L'],tables['P'],out)
    return out.getvalue()



def verified(left,right,report):
    import re
    paths = [Path(p).absolute() for p in (left,right,report)]
    for p,kind in zip(paths,('author','check','compare')):
        suffix = r'\.json' if kind=='compare' else ''
        require(p.parent==verification.STATE and p.resolve()==p and
                re.fullmatch('revision_market_'+kind+'_[0-9]{2}'+suffix,p.name),'location')
    left,right,report = paths
    evidence = json.loads(verification.read(report),object_pairs_hook=verification.unique)
    require(evidence['status']=='PASS' and evidence['stage']=='A' and
            set(evidence['tables'])==set('DTFHJLPR'),'A not verified')
    m,h,l = verification.publication(left,'A','author')
    n,g,r = verification.publication(right,'A','independent')
    require([h,g]==[evidence['author_sha256'],evidence['check_sha256']] and
            evidence['journals']==[l,r] and m['ref']==n['ref']==evidence['availability'],'binding')
    tables = {}
    for k in 'DJLP':
        a = verification.content(left,m,k)
        b = verification.content(right,n,k)
        delta = verification.compare(k,a,b)
        require(evidence['tables'][k]==dict(rows=len(a),columns=len(a.columns),max_delta=delta),'verification')
        tables[k] = a
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('author','independent','compare'):
        parser.add_argument(name)
    x = parser.parse_args()
    sys.stdout.write(summarize(verified(x.author,x.independent,x.compare)))


if __name__=='__main__':
    main()
