"""One pair per industry. Ranking is known before entry."""
import numpy as np
from .rules181 import GROUPS,PAIRS,week
from .rules186 import delayed
from .rules187 import SETS,SECTOR,FILES as PRIOR

FILES=(*PRIOR,'rules187.py')


def stages(w):
    # Columns sorted by weekly change, column zero is the worst performer.
    a=w[:,0]
    b=w[:,1:].mean(1)
    first=lambda v: np.flatnonzero(np.r_[v<0,True])[0]
    return (first(a)<first(b),a[-1]<0 and b[-1]>0 and b[-2]<0,
            b.sum()<0 and (np.cumsum(a-b)[-3:]<0).all())


def rules(p):
    z,s,u=week(p)[0]
    y=p.close[:,:,45]
    masks={k:np.zeros_like(u) for k in 'ABCDTU'}
    for g in SETS:
        start=np.full(3,p.first)
        for t in np.flatnonzero(u[:,g].any(1)):
            if t<p.first or t+5>=len(y):
                continue
            j=np.asarray(g)[np.argsort(z[t,g],kind='stable')]
            v=y[t-5:t+1,j]
            if not u[t,j[0]] or not np.isfinite(v).all():
                continue
            for q,(ok,keys) in enumerate(zip(stages(np.log(v[1:]/v[:-1])),GROUPS)):
                if ok and t>=start[q]:
                    for k,h in zip(keys,j[:2]):
                        masks[k][t,h]=True
                    start[q]=t+6
    return {k:delayed(p,z,s,e) for k,e in masks.items()}


def matched(p,x,y):
    assert np.array_equal(x['day'],y['day'])
    m=(x['q']>0)&(y['q']>0)
    def net(r):
        a=r[m]
        i=a['day']+p.first
        return a['net']/a['debit']-(p.market[i+a['sell']//54,a['sell']%54,0]/p.market[i,a['buy'],0]-1)
    value=np.minimum(x['debit'][m],y['debit'][m])*(net(x)-net(y))/100
    early=x['day'][m]<p.split
    masks=[a&np.isfinite(value) for a in (early,~early)]
    return dict(paired=[v.sum() for v in masks],equal=[value[v].sum() for v in masks],
                alone=[(x['net']-y['net'])[~m].sum()/100,int((~m).sum())])


def detail(p,b,arr,cfg):
    extra={}
    def bygroup(r):
        return r[np.lexsort((SECTOR[r['j']],r['day']))]
    for k,d in GROUPS:
        x,y=bygroup(b[k]),bygroup(b[d])
        group=SECTOR[x['j']]
        assert np.array_equal(group,SECTOR[y['j']]) and np.all(x['j']!=y['j'])
        extra[k]=dict(**matched(p,x,y),industries=[(x['net']-y['net'])[group==j].sum()/100
                                                  for j in range(len(SETS))])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]['industries']
    return dict(sector=sum(t)>max(t))
