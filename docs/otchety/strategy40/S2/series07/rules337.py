"""Paired duration experiments on a chronological reservation calendar."""
from dataclasses import replace
import numpy as np
from .rules336 import sources,calendar,install,morning,changes,coverage,VARIABLE,FILES as OLD

FILES=(*OLD,'rules336.py')
PAIRS=list(zip('ABC','TUV',[0.]*3))
GROUPS=[tuple(g) for g in ('AT','BU','CV','W')]


def prepare(p,k,r,cfg,earlier):
    i,j=r['day']+p.first,r['j']
    r['episode'],r['effective']=r['day'],1
    r['origin'],r['release']=p.origin[k][i,j],p.release[k][i,j]


def setup(p,src,m):
    strong=src[1][0].signal
    assert not (strong&~m.signal).any()
    src[1]=m,2
    src[2]=src[2][0],src[2][1]+3
    i,j=np.indices(strong.shape)
    d=i-p.first
    n=d+7*j
    blank=np.full_like(n,np.nan,float)
    src[5]=replace(m,reference=blank,scale=blank,shock=blank),np.choose(n//22%3,[2,34,51])
    codes=dict(W=5*((n%22==0)&(d>=0)&(i+4<len(n))))
    end=dict(W=d+4)
    due=dict(W=np.full_like(d,224))
    for (k,r,_),order in zip(PAIRS,((1,4),(1,2,4),(1,2,3,4))):
        x=codes[k]=codes[r]=calendar(p,src,order)
        end[k]=end[r]=d+np.where(x==3,1,4)
        due[k]=np.where((x==3)|((x==1)&~strong),62,224)
        due[r]=np.where(x>0,62,224)
    rules=install(p,src,(codes,due,end))
    p.prepare=prepare
    return rules


def rules(p):
    return setup(p,sources(p),morning(p)[0])


def detail(p,b,arr,cfg):
    extra={}
    for k,x in b.items():
        extra[k]=dict(counts=[((x['origin']==h)&(x['q']>0)).sum() for h in range(1,6)],
                      pieces=[x['net'][x['origin']==h].sum()/100 for h in range(1,6)])
    for (k,r,_),flag in zip(PAIRS,(4,2,3)):
        x,y=b[k],b[r]
        for field in ('day','j','origin','release','guard','posted','buy','q','debit','status'):
            assert np.array_equal(x[field],y[field])
        def count(which):
            return [(which&mask&(x['q']>0)).sum() for mask in (x['day']<p.split,x['day']>=p.split)]
        z=extra[k]
        z.update(regular=changes(p,x,b['W'],cfg),changed=count(x['sell']!=y['sell']),
                 added=count(x['origin']==flag))
        if k!='A':
            key='A' if k=='B' else 'B'
            z.update(previous=changes(p,x,b[key],cfg),
                     delta=[v.sum()/100 for v in np.split(arr[k]['net']-arr[key]['net'],[p.split])])
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(regular=min(t['regular']['scaled'])>0,previous=k=='A' or min(t['delta'])>0,
                goals=all(s['base']['tests'][k]['goals']),
                robust=all(min(s[h]['extra'][k][label])>0 for h in ('base','b7','late','joint','b12')
                           for label in ('cut','delta_cut')))


def power(k,s):
    z=s['extra'][k]
    return coverage(s,'TUVW') and min(z['changed']+z['added'])>=10
