"""Breadth and a two-group spread. Quotes after the decision never veto fills."""
import numpy as np
from dataclasses import replace
from book import Rule,shock
from k12dev import NAMES,past
from market import others
from rules59 import previous

IDS=[NAMES.index(k) for k in 'SBER VTBR MOEX LKOH NVTK TATN'.split()]
GROUPS=[tuple('ABD'),tuple('CL')]
PAIRS=[('A','D',0.),('B','D',0.),('C','L',0.)]


def rules(p):
    ref=previous(p.close[:,:,53])
    c=p.close[:,:,2]
    x,s,e=shock(ref,c)
    valid=np.isfinite(x)&p.present[:,:,1:4].all(2)
    background=others(x,valid)
    eligible=np.isfinite(background)&valid&np.isfinite(p.market[:,1:4,0]).all(1)[:,None]
    e &= eligible & (p.close[:,:,3]<np.sqrt(c*ref))
    width=(((x<0)&valid).sum(1,keepdims=True)-(x<0).astype(int))/(valid.sum(1,keepdims=True)-1).clip(min=1)
    pause=abs(np.log(p.market[:,3,3]/p.market[:,2,3]))[:,None]
    d=Rule(ref,x,s,e,e,np.full_like(x,np.inf),c,4,10)
    a=replace(d,accept=e&(width<=1/3))
    b=replace(d,accept=e&(width>=2/3)&(x-background < -s)&(pause<=.25*s))
    vec=np.where(valid,x,np.nan)[:,IDS]
    diff=vec[:,:3].mean(1)-vec[:,3:].mean(1)
    sig=past(diff[:,None],60,120,mad=True)
    spread=np.full_like(x,np.nan)
    spread[:,IDS]=diff[:,None]*np.array([1]*3+[-1]*3)
    trading=eligible & (sig>0) & (abs(spread)>2*sig)
    group=replace(d,reference=c/np.exp(spread),shock=spread,
                  scale=np.broadcast_to(sig,s.shape),signal=trading,accept=trading,
                  side=0,exit='mixed',budget='groups')
    return dict(A=a,B=b,D=d,C=group,L=replace(group,accept=trading&(spread<0),side=1,exit='target'))


def examine(p,books,cfg):
    info={}
    for k in 'AB':
        b=books[k]
        f=b[b['q']>0]
        d=f['day']+p.first
        change=p.market[d,f['sell'],0]/p.market[d,f['buy'],0]-1
        good=np.isfinite(change)
        excess=f['net'][good]-change[good]*f['debit'][good]
        info[k]=dict(missing=(~good).sum(), sum_rub=excess.sum()/100)
    b=books['C']
    day=np.zeros((len(p.days),2))
    np.add.at(day,(b['day'],(b['side']<0).astype(int)),b['debit']/100.)
    pair=day.min(1)>0
    gap=np.abs(day[:,0]-day[:,1])
    info.update(dates=pair.sum(),halves=[pair[:p.split].sum(),pair[p.split:].sum()],
                orphan=(day.max(1)>0).sum()-pair.sum(),gap_max=gap.max(),
                gap_total=gap.sum()/max(1.,day.sum()))
    return info
