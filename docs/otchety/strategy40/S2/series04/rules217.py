"""Final joint calendar: prior reservations win even if filled orders end sooner."""
from dataclasses import replace
import numpy as np
from series03.rules161 import recovery
from .rules180 import scale,normalized,rules as passive
from .rules184 import source
from .rules193 import rules as fixed,FILES as PRIOR
from .rules179 import rules as morning
from .rules206 import cuts
from .longbook import order

FILES=(*PRIOR,'rules193.py','rules180.py','rules181.py','rules182.py','rules184.py',
       'rules206.py','../series03/rules161.py')
GROUPS=[tuple('ABCDT')]
PAIRS=[('A','D',0.),('B','A',0.),('C','B',0.)]
MATCH=False


def assign(n,w,h):
    free=np.zeros(n.shape[1],int)
    choice=np.zeros_like(n,int)
    for i in np.flatnonzero((n|w|h).any(1)):
        code=np.select([n[i],w[i],h[i]],[1,2,3])
        choice[i]=np.where(free<=i,code,0)
        free=np.where(choice[i]>0,i+np.where(choice[i]==3,2,6),free)
    return choice


def rules(p):
    n=fixed(p)['A']
    d=morning(p)['D']
    h=recovery(p)
    z,s,w=source(p)
    t=passive(p)['D']
    result=dict(D=d,T=t)
    p.codes={}
    for k in 'ABC':
        a=assign(n.signal,w&(k!='A'),h.signal&(k=='C'))
        p.codes[k]=a
        def combined(v,m,u):
            return np.where(a==3,u,np.where(a==2,m,v))
        result[k]=order(p,combined(n.shock,z,h.shock),combined(n.scale,s,h.scale),
                        a>0,combined(n.anchor,278,62))
    return result


def detail(p,b,arr,cfg):
    extra={}
    for k,r,_ in PAIRS:
        x=b[k]
        code=p.codes[k][x['day']+p.first,x['j']]
        t=scale(p,x)
        v=cuts(p,arr[k]['net'])
        z=b[r]
        if k=='A':
            assert np.array_equal(x['q'],z['q'])
            change=x['sell']!=z['sell']
            lost=gained=0
        else:
            change=code==3
            prior={(v['day'],v['j']):v for v in z}
            gained=0
            for row in x:
                old=prior.pop((row['day'],row['j']),None)
                if old is None:
                    gained+=row['net']
                else:
                    assert old['net']==row['net']
            lost=sum(t['net'] for t in prior.values())
            assert x['net'].sum()-z['net'].sum()==gained-lost
        extra[k]=dict(comparison=normalized(t,scale(p,z)),calendar=normalized(t,scale(p,b['T'])),
                      sources=[x['net'][code==a].sum()/100 for a in range(1,4)],
                      sizes=[((code==a)&(x['q']>0)).sum() for a in range(1,4)],
                      counts=[(change&m).sum() for m in (x['day']<p.split,x['day']>=p.split)],
                      lost=lost/100,gained=gained/100,**v)
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,normal=min(t['calendar'])>0,
                goals=all(s['base']['tests'][k]['goals']),
                cuts=all(min(s[h]['extra'][k]['cut'])>0 for h in ('base','joint')))


def power(k,s):
    return k!='A' or min(s['extra'][k]['counts'])>=10
