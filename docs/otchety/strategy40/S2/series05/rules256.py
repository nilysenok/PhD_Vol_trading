"""One combined wallet per name, morning before evening, no same-date recycling."""
from dataclasses import replace
import numpy as np
from series04.rules179 import rules as original
from .rules234 import split,low,strongest,lag,scale,normalized,rules as two,FILES as PRIOR
from .rules224 import block,starts

FILES=(*PRIOR,'rules234.py','at_open.py')
VARIABLE=True
MATCH=False
GROUPS=[tuple('ABCDT')]
PAIRS=[('A','D',0.),('B','A',0.),('C','A',0.)]


def prior(p):
    y=p.close[:,:,45]
    h,_,x=split(y,p.open[:,:,1])
    m,_,_=split(p.market[:,45,3,None],p.market[:,1,0,None])
    raw=low(x)&np.isfinite(h+m)
    return block(p,starts(p,raw)&(lag(strongest(y))==1),5)&(h<x/2)


def assign(n,m,wait):
    kind=np.zeros_like(n,int)
    next_day=np.zeros(n.shape[1],int)
    for i in np.flatnonzero((n|m).any(1)):
        available=next_day<=i
        kind[i]=np.where(available,np.where(m[i],2,n[i]&~wait[i]),0)
        next_day=np.where(kind[i]>0,i+6-(kind[i]==2),next_day)
    return kind


def rules(p):
    n=original(p)['B']
    m=two(p)['A']
    wait=prior(p)
    assert np.array_equal(m.accept,(lag(wait)==1)&(p.close[:,:,1]<p.close[:,:,0]))
    p.mixed=True
    p.entries={}
    p.early=lambda p,k,i,j,o,q,cfg:k=='C' and p.entries[k][i,j]==2 and n.signal[i,j]
    p.quick=46
    a=assign(n.signal,m.accept,np.zeros_like(wait))
    b=assign(n.signal,m.accept,wait)
    out={}
    for k,z in zip('ABCDT',(a,b,a,n.signal.astype(int),m.accept*2)):
        ev=z==1
        e=z>0
        p.entries[k]=np.where(ev,46,2)
        due=np.where(ev,n.anchor,224)
        if k=='C':
            for i,j in zip(*np.where((z==2)&~n.signal)):
                due[i,j]=next((54*h+46 for h in range(1,4) if n.signal[i+h,j]),224)
        out[k]=replace(m,signal=e,accept=e,anchor=due,reference=np.where(ev,n.reference,m.reference),
                       shock=np.where(ev,n.shock,m.shock),scale=np.where(ev,n.scale,m.scale))
    return out


def detail(p,b,arr,cfg):
    extra={}
    for k,h,_ in PAIRS:
        x=b[k]
        retained={(v['day'],v['j'],v['buy']):v for v in x}
        sources=[]
        skipped=[]
        delta=0
        for t in 'DT':
            kept=lost=0
            for v in b[t]:
                y=retained.pop((v['day'],v['j'],v['buy']),None)
                if y is None:
                    lost+=int(v['net'])
                    continue
                assert v['q']==y['q'] and v['o']==y['o']
                kept+=int(y['net'])
                delta+=int(y['net']-v['net'])
            sources.append(kept/100)
            skipped.append(lost/100)
        assert not retained and sum(v['net'].sum() for v in [b['D'],b['T']])+delta-round(100*sum(skipped))==x['net'].sum()
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,b[h])),lost=skipped,sources=sources,
                      change=delta/100,early=(x['early_due']>0).sum(),miss=x['early_miss'].sum(),
                      independent=min(v.sum()/100 for t in 'DT'
                                      for v in np.split(arr[k]['net']-arr[t]['net'],[p.split])))
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,standalone=t['independent']>0,trim=min(t['delta_cut'])>0)
