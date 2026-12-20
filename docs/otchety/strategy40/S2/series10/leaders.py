"""Freeze turnover ranks on each month boundary. Do not repair a peer after a missing bar."""
import numpy as np
from k12dev import NAMES
from rules68 import SECTORS
from .fx import features

GROUPS=tuple(tuple(NAMES.index(name) for name in g.split()) for g in SECTORS)


def rank(turn):
    leaders={}
    for g in GROUPS:
        if np.all(np.isfinite(turn[list(g)])):
            leaders[g]=min(g,key=lambda j:(-turn[j],j))
    chosen={}
    for g,l in leaders.items():
        for j in g:
            if turn[l]<=turn[j]:
                continue
            other=[w for w in leaders.values() if w!=l and turn[w]>turn[j]]
            if other:
                w=min(other,key=lambda k:(abs(np.log(turn[k])-np.log(turn[l])),k))
                chosen[j]=(l,w,np.log(turn[l]/turn[j]),np.log(turn[w]/turn[j]))
    return chosen


def calendar(p):
    month=p.calendar.year.to_numpy()*12+p.calendar.month.to_numpy()
    amount=np.nansum(p.close*p.volume,axis=2)
    result={}
    for m in np.unique(month[p.first:]):
        x=amount[month==m-1]
        turn=np.full(amount.shape[1],np.nan)
        for j,v in enumerate(x.T):
            if (v>0).sum()>=10:
                turn[j]=np.median(v[v>0])
        result[m]=rank(turn)
    return [result.get(m,{}) for m in month]


def select(p,peers,i,j,h):
    if j not in peers[i]:
        return None
    l,w,u,v=peers[i][j]
    if not p.present[i,[l,w],h-3:h].all():
        return None
    a,b=np.log(p.close[i,[l,w],h-1]/p.open[i,[l,w],h-3])
    return (l,w,float(a),float(b),float(u),float(v))


def decide(p,i,j,pair,lag):
    if pair is None:
        return 'unpaired',(True,True,False)*2
    if not p.fx[lag][0][i]:
        return 'no_update',(True,True,False)*2
    all_values=[features(p,i,k,lag) for k in (j,pair[0],pair[1])]
    if not all(v[0] for v in all_values):
        return 'no_beta',(True,True,False)*2
    own,lead,alt=(round(float(v[3]),10) for v in all_values)
    def rule(g,down):
        high=g<min(0.,own)
        return down and high,not high,down and own<min(0.,g)
    a,b,c=rule(lead,pair[2]<0)
    if a:
        reason='heavy_down'
    elif not b:
        reason='heavy_up'
    else:
        reason='own' if own<min(0.,lead) else 'other'
    return reason,(a,b,c,*rule(alt,pair[3]<0))


def panel_fields(p,i,j,peer,lag):
    own=features(p,i,j,lag)
    x=(*own,0.,0.,0.,0.,0.) if peer is None else (*own,1.,*peer[2:])
    if peer is None:
        return x,(0.,0.,0.,0.)
    related=features(p,i,peer[0],lag)
    outside=features(p,i,peer[1],lag)
    if not (own[0] and related[0] and outside[0]):
        return x,(0.,0.,0.,0.)
    return x,(1.,related[2],related[3],related[3]-own[3])
