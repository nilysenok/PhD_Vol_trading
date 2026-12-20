"""Monthly purged forecasting. Preserve all five decisions and all six pair contrasts."""
from collections import defaultdict
from math import fsum
import numpy as np
from admit8 import cond as c
import influence,reliable_observed,support_rank

MODELS = [c.BASE,c.RAW,c.DELTA,c.QUAD,c.QDELTA]
PAIRS = [(2,0),(1,0),(2,1),(3,0),(4,3),(4,0)]


def arrays(rows):
    x=np.array([r.x for r in rows],float)
    z=np.array([r.z for r in rows],float)
    observed=x[:,-1].astype(bool)
    assert not z[~observed].any()
    return x,z,observed


def sensitivity(matrix,dates):
    if not len(matrix):
        return None
    rows=[influence.summarize(v,dates) for v in matrix]
    return {k:[float(np.median([r[k] for r in rows])),max(r[k] for r in rows)] for k in rows[0]}


def predict(train,test,publications):
    x,z,old=arrays(train)
    u,v,new=arrays(test)
    known=[publications[r.day] for r in train]
    assert all((d is not None)==b for d,b in zip(known,old))
    support=support_rank.audit(x,z,old,known) if old.any() else None
    weights=influence.weights(x,z,old,u,v,new)
    days=[r.day for r in train]
    base=sensitivity(weights[c.BASE],days)
    extra=sensitivity((weights[c.DELTA]-weights[c.BASE])[new],days) if old.any() else None
    model,sizes=reliable_observed.predict(train,test,old,new)
    for k in MODELS:
        expected=np.einsum('ij,j->i',weights[k],np.array([r.gross for r in train]))
        np.testing.assert_allclose(model[k],expected,atol=1.e-7,rtol=1.e-8)
    for a,b in [(c.DELTA,c.BASE),(c.RAW,c.BASE),(c.QDELTA,c.QUAD)]:
        np.testing.assert_array_equal(model[a][~new],model[b][~new])
    if new.any() and old.any():
        assert sizes[c.DELTA]==support['X']['retained_columns']
        assert sizes[c.QDELTA]==support['Q']['retained_columns']
    return model,dict(train=len(x),days=len(set(days)),observed=int(old.sum()),test=len(u),
            eligible=int(new.sum()),support=support,base=base,innovation=extra,dimensions=sizes,
            last_known=str(max(r.known.date() for r in train)))


def forecasts(tests,labels,publications):
    c._validate(tests)
    ordered=sorted(tests,key=lambda x:(x.order,x.symbol))
    groups=defaultdict(list)
    full={}
    for r in ordered:
        groups[r.day.replace(day=1)].append(r)
        known=labels.get((r.day,r.symbol))
        assert full.setdefault(r.day,known is not None)==(known is not None)
        assert r.fill is None and r.gross==r.fee==0
        if known is not None:
            assert known.day==r.day and known.known.date()>r.day
            assert known.x==r.x and known.z==r.z
    old=sorted(labels.values(),key=lambda x:(x.order,x.symbol))
    scored,folds,excluded=[],{},[]
    for first,test in groups.items():
        train=[r for r in old if r.known.date()<first]
        if len(train)<128 or len({r.day for r in train})<63:
            continue
        estimates,meta=predict(train,test,publications)
        folds[str(first)]=meta
        for i,q in enumerate(test):
            if full[q.day]:
                r=labels[q.day,q.symbol]
                scored.append((r,{k:c._score(r,float(estimates[k][i])) for k in MODELS}))
            else:
                excluded.append([str(q.day),q.symbol,*[float(estimates[k][i]) for k in MODELS]])
    return scored,folds,excluded


def summary(scored,prior):
    if not scored:
        return None
    def one(a,b):
        values = c._metrics(scored,a,b)
        fills = sum(z[a].filled for _,z in scored)
        overlap = values['both']+values['fills_changed']
        before = fsum(prior[x.day,x.symbol]*(int(z[a].filled)-int(z[b].filled)) for x,z in scored)
        values.update(fills=fills,overlap=values['both']/overlap if overlap else None,
                      before=before,break_even=(values['new_net']/fills+.1 if fills else None))
        assert abs(values['net_delta']-values['added_net']+values['dropped_net'])<1e-8
        return values
    return [one(MODELS[i],MODELS[j]) for i,j in PAIRS]


def measure(tests,labels,path,prior,publications):
    scored,folds,excluded=forecasts(tests,labels,publications)
    with path.open('xb') as f:
        np.savez_compressed(f,excluded=np.asarray(excluded,str),days=[str(r.day) for r,z in scored],
             tickers=[r.symbol for r,z in scored],forecast=[[z[k].forecast for k in MODELS] for r,z in scored],
             net=[r.gross-r.fee for r,z in scored],paid=[r.fill is not None for r,z in scored],
             before=[prior[r.day,r.symbol] for r,z in scored],gross=[r.gross for r,z in scored],
             available=[bool(r.x[-1]) for r,z in scored])
    def groups(key):
        buckets = defaultdict(list)
        for r,z in scored:
            buckets[key(r)].append((r,z))
        return {k:summary(v,prior) for k,v in sorted(buckets.items())}
    def halves(r):
        return 'first' if r.day.year<=2018 else 'second'
    return dict(folds=folds,excluded=len(excluded),parts=groups(halves),year=groups(lambda r:str(r.day.year)),symbol=groups(lambda r:r.symbol),
                available=groups(lambda r:halves(r)+str(int(r.x[-1]))),total=summary(scored,prior))
