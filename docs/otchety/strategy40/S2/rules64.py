"""Morning shock against slot-normalized turnover."""
from dataclasses import replace
import numpy as np
from book import Rule, shock
from k12dev import past

PAIRS = [(key,'D',0.) for key in 'ABC']
GROUPS = [('A','B','C','D')]


def rules(p):
    ref = p.open[:,:,1]
    c = p.close[:,:,1:4]
    valid = np.isfinite(c).all(2)
    x,s,event = shock(ref,np.where(valid,c[:,:,2],np.nan))
    turn = p.low[:,:,1:4] * p.volume[:,:,1:4]
    z = np.stack([u/past(u,20,40) for u in turn.transpose(2,0,1)],axis=2)
    w = np.log(p.high[:,:,1:4].max(2)/p.low[:,:,1:4].min(2))
    usual = past(w,20,40)
    event &= np.isfinite(z).all(2) & np.isfinite(usual)
    a = z.mean(2)>=2
    b = (z.mean(2)<1) & (w>usual)
    weak = (np.diff(c,axis=2)<0).all(2) & (np.diff(z,axis=2)<0).all(2)
    d = Rule(ref,x,s,event,event,np.full_like(x,np.inf),c[:,:,2],4,10)
    return {k: replace(d,accept=event & constraint)
            for k,constraint in zip('ABCD',(a,b,weak,event))}
