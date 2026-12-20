"""One executable pair of paid positions, never reallocating the other name's reserve."""
import numpy as np
from k12dev import past
from .crowd import FILES,VARIABLE,GROUPS,PAIRS,trade as ledger,detail as summary,make,power as enough


def history(p):
    p.flow=np.where(p.present[:,:,-1],np.nansum(p.low*p.volume,axis=2),np.nan)
    p.before=past(p.flow,20,40)
    p.vol8=past(np.where(p.present[:,:,-1],p.volume[:,:,8],np.nan),20,40)


def choice(p,k,i,ready,owners,cfg):
    ids=[j for j in ready if p.close[i,j,1]<p.raw[i-4,j]]
    if len(ids)<2:
        return set()
    a,b=sorted(ids,key=lambda j:(ready[j]['buy'],j))[:2]
    for j,m in [(a,b),(b,a)]:
        ready[j]['pair_id'],ready[j]['mate']=i-p.first-3,m
    if k=='T':
        return set()
    if k=='U':
        return {a,b}
    def rank(j):
        if k=='A':
            return p.close[i,j,1]/p.raw[i-4,j]
        if k=='B':
            return np.mean(p.flow[i-3:i,j])/p.before[i-4,j]
        return ready[j]['q']/p.vol8[i,j]
    if not np.isfinite(rank(a)+rank(b)):
        return set()
    return {min([a,b],key=lambda j:(rank(j),j))}


def rules(p):
    history(p)
    r=make(p,choice)
    p.extra_fields.extend([('pair_id','i4'),('mate','i2')])
    return r


def trade(p,r,cfg,groups):
    b=ledger(p,r,cfg,groups)
    for x in b.values():
        x['mate'][x['pair_id']==0]=-1
    return b


def terms(p,x,y):
    mask=(x['pair_id']>0)&(x['pair_id']==y['pair_id'])&(x['mate']==y['mate'])
    i=x['day']+p.first
    def pct(a):
        e=p.market[i,a['buy'],0]
        u=p.market[i+a['sell']//54,a['sell']%54,0]
        return a['net']/np.maximum(a['debit'],1)-(u/e-1)
    diff=pct(x)-pct(y)
    table=np.zeros((2,4))
    for ident in np.unique(x['pair_id'][mask]):
        both=mask&(x['pair_id']==ident)
        n=both.sum()
        assert n==2
        if not (x['sell'][both]!=y['sell'][both]).any():
            continue
        w=min(x['debit'][both].min(),y['debit'][both].min())
        common=np.minimum(x['debit'][both],y['debit'][both])
        cash=x['net'][both]/x['debit'][both]-y['net'][both]/y['debit'][both]
        table[int(ident-1>=p.split)]+=[1,(w*cash).sum()/100,np.nansum(common*diff[both])/100,
                                      int(np.isfinite(diff[both]).all())]
    return table


def detail(p,b,arr,cfg):
    z=summary(p,b,arr,cfg)
    for k in 'ABC':
        z[k].update(pair_t=terms(p,b[k],b['T']),pair_u=terms(p,b[k],b['U']))
    return z


def power(k,s):
    t=s['extra'][k]
    return enough(k,s) and all(min(t[h][:,3])>=10 for h in ('pair_t','pair_u'))


def checks(k,s):
    z=s['base']['extra']
    t=z[k]
    return dict(cash=all(min(np.subtract(t['adjusted'],z[h]['adjusted']))>0 for h in 'TU'),
                timely=min(*t['term'],*t['short']['term'])>0,frequent=min(t['frequent'])>0,
                paired_index=all(min(t[h][:,2])>0 for h in ('pair_t','pair_u')))
