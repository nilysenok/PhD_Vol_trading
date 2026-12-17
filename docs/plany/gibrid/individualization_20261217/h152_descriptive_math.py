"""Scalar fixed-row descriptive metrics and hindsight action capacity; no fitting."""
import math
from collections import Counter

TOL=1e-11


def qlike(r):
    z=r-1.
    return math.fsum((z,-math.log1p(z))) if abs(z)<.5 else math.fsum((r,-1.,-math.log(r)))


def oracle(ratios,weights,labels):
    gain=[]
    for key in sorted(set(labels)):
        indices=[j for j,label in enumerate(labels) if label==key]
        W=math.fsum(weights[j] for j in indices)
        A=math.fsum(weights[j]*ratios[j] for j in indices)
        require(W>0 and A>0,'ORACLE_POSITIVE')
        gain.append(W*qlike(A/W))
    return math.fsum(gain)


def require(ok,message):
    if not ok: raise ValueError('H152_DESCRIPTIVE:'+message)


def analyze(rows,names,h):
    counts=Counter(r['ticker'] for r in rows)
    require(set(counts)==set(names) and len(names)==17,'FIXED17')
    require(len({(r['ticker'],r['date']) for r in rows})==len(rows),'DUPLICATE')
    for row in rows:
        require('2018-01-01'<=row['date'][:10]<row['tp'][:10]<'2019-01-01','YEAR')
        require(all(math.isfinite(row[k]) and row[k]>0 for k in ('H152_P22','rv')),'POSITIVE_FINITE')
    ratios=[r['rv']/r['H152_P22'] for r in rows]
    require(all(math.isfinite(r) and r>0 for r in ratios),'RATIO')
    weights=[1/(17*counts[r['ticker']]) for r in rows]
    loss=math.fsum(w*qlike(r) for w,r in zip(weights,ratios))
    papers=[]
    for name in names:
        at=[j for j,r in enumerate(rows) if r['ticker']==name];n=len(at)
        errors=[rows[j]['H152_P22']-rows[j]['rv'] for j in at]
        mean_ratio=math.fsum(ratios[j] for j in at)/n
        papers.append(dict(h=h,ticker=name,n=n,mean_ratio=mean_ratio,
            constant_oracle_gain=qlike(mean_ratio),qlike=math.fsum(qlike(ratios[j]) for j in at)/n,
            rmse=math.sqrt(math.fsum(e*e for e in errors)/n),mae=math.fsum(abs(e) for e in errors)/n))
    gains={k:oracle(ratios,weights,labels) for k,labels in dict(
        overall=['ALL']*len(rows),origin=[r['date'] for r in rows],name=[r['ticker'] for r in rows]).items()}
    require(all(-TOL<=g<=loss+TOL for g in gains.values()),'ORACLE_BOUND')
    require(all(g+TOL>=gains['overall'] for g in gains.values()),'NESTED_ANCHOR')
    require(abs(math.fsum(p['qlike']/17 for p in papers)-loss)<=TOL,'M17_IDENTITY')
    errors=[r['H152_P22']-r['rv'] for r in rows]
    summary=dict(h=h,n=len(rows),m17_qlike=loss,
        pooled_rmse=math.sqrt(math.fsum(e*e for e in errors)/len(rows)),
        pooled_mae=math.fsum(abs(e) for e in errors)/len(rows))
    summary.update({k+'_oracle_gain':g for k,g in gains.items()})
    return summary,papers
