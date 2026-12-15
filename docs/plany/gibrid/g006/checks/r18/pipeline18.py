"""Pure frozen-block assembly; no reader and no loss evaluation."""
from bisect import bisect_left
from math import isfinite
from model import issue
from timeline import fit_history
from composition import NAMES


def issue_block(history,queries,cut,branch):
    models={n:fit_history(history,cut,n,branch)for n in NAMES}
    output=[];seen=set()
    for q in queries:
        key=q['ticker'],q['s']
        if key in seen:raise ValueError('duplicate current query')
        seen.add(key)
        if q['ticker']not in models or q['s']<cut:raise ValueError('query key/cut')
        answer=issue(models[q['ticker']],q)
        output.append(dict(q,answer=answer,zbar=models[q['ticker']].avg[3]if models[q['ticker']].ready else None))
    return models,output


def target(days,values,s,h=22):
    if len(days)!=len(values)or sorted(set(days))!=list(days):raise ValueError('invalid original personal axis')
    i=bisect_left(days,s)
    if i==len(days)or days[i]!=s:return None
    j=i+h
    if j>=len(days):return None
    return days[j],values[j]


def label(issued,axes):
    """After own block seal, attach actual labels without changing fixed queries."""
    out=[]
    for r in issued:
        days,values=axes[r['ticker']];v=target(days,values,r['s'])
        if v is not None:out.append(dict(r,real=True,tp=v[0],Y=v[1]))
    return out


def eval_mask(r,start,stop):
    return bool(r['real']and start<=r['s']<stop and start<=r['tp']<stop and isfinite(r['Y'])and r['Y']>0)
