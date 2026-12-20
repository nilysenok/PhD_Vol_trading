"""One leading stock and alternative hedge selection by past price response."""
from dataclasses import replace
import numpy as np
from book import Rule
from k12dev import NAMES

IDS=[NAMES.index(key) for key in 'LKOH NVTK TATN SBER VTBR MOEX'.split()]
PAIRS=[(k,'D',0.) for k in 'ABC']
GROUPS=[tuple('ABCD')]


def rules(p):
    ref=p.open[:,:,1]
    c=p.close[:,:,2]
    x=np.log(c[:,IDS]/ref[:,IDS])
    m=np.log(p.market[:,2,3]/p.market[:,1,0])
    rows=np.flatnonzero(p.present[:,IDS,1:3].all((1,2))&np.isfinite(p.market[:,1:3]).all((1,2)))
    event=np.zeros_like(c,dtype=bool)
    masks={k:event.copy() for k in 'ABC'}
    shock={k:np.full_like(c,np.nan) for k in 'ABCD'}
    scale=np.full_like(c,np.nan)
    for h in range(60,len(rows)):
        i=rows[h]
        history=rows[h-60:h]
        a=x[history]
        b=m[history]
        if history[0]<i-120 or not (b*b).sum()>0:
            continue
        s=1.4826*np.median(abs(a-np.median(a,axis=0)),axis=0)
        if s.min()<=0:
            continue
        scale[i,IDS]=s
        z=x[i]/s
        j=int(np.argmin(z))
        if z[j]>=-2:
            continue
        event[i,IDS[j]]=True
        shock['D'][i,IDS[j]]=x[i,j]
        same = np.arange(3)+3*(j//3)
        other_ids = np.arange(3)+3*(1-j//3)
        gap=((a-a[:,j,None])**2).mean(axis=0)
        gap[j]=np.inf
        beta=(a*b[:,None]).sum(0)/(b*b).sum()
        sector=same[np.argmin(gap[same])]
        remote=other_ids[np.argmin(abs(beta[other_ids]-beta[j]))]
        for key,pool in zip('ABC',([sector],[remote],other_ids)):
            spread=x[i,j]-x[i,pool].mean()
            if spread < 0:
                shock[key][i,IDS[j]]=spread
                masks[key][i,IDS[j]]=True
                for other in pool:
                    shock[key][i,IDS[other]]=-spread
                    masks[key][i,IDS[other]]=True
    d=Rule(ref,shock['D'],scale,event,event,np.full_like(c,np.inf),c,3,9,budget='groups')
    w=np.ones_like(c)
    w[shock['C']>0]=1/3
    return dict(D=d,**{k:replace(d,signal=event|v,accept=v,shock=shock[k],side=0,
                                  exit='mixed',weight=w if k=='C' else 1.)
                       for k,v in masks.items()})


def pairs(p,books):
    info={}
    for k in 'ABC':
        b=books[k]
        amount=np.zeros((len(p.days),2))
        np.add.at(amount,(b['day'],(b['side']<0).astype(int)),b['debit']/100.)
        present=amount.min(axis=1)>0
        total=(amount.sum(axis=1)>0).sum()
        info[k]=dict(dates=present.sum(),halves=[present[:p.split].sum(),present[p.split:].sum()],
                     orphan=total-present.sum(),avg=amount.sum()/max(1,total),
                     imbalance=np.abs(amount[:,0]-amount[:,1]).sum()/max(1.,amount.sum()))
    return info
