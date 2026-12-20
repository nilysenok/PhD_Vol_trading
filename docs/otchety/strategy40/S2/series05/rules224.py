"""Only prior levels enter the leader ranks. Each calendar is locked separately."""
from dataclasses import replace
import numpy as np
from series03.night import events,starts
from series03.rules153 import regimes
from series04.rules180 import scale,normalized
from series04.longbook import GROUPS,PAIRS,block
from .rules218 import morning,lag,FILES as PRIOR

FILES=(*PRIOR,'rules218.py','../series04/rules180.py')
MATCH=False


def leaders(metric,valid):
    n=valid.sum(1,keepdims=True)
    order=np.argsort(np.where(valid,-metric,np.inf),axis=1,kind='stable')
    rank=np.argsort(order,axis=1)
    return valid&(rank<(n+2)//3)&(n>=13)


def past_window(y,length):
    padded=np.pad(y[:-1],((length,0),(0,0)),constant_values=np.nan)
    return np.lib.stride_tricks.sliding_window_view(padded,length,axis=0)


def strength(y):
    w=past_window(y,252)
    peak=np.max(w,axis=2)
    valid=np.isfinite(peak)
    a=leaders(w[:,:,-1]/peak,valid)
    b=leaders(w[:,:,-1]/w[:,:,-127],valid)
    ok,levels=regimes(y)
    d=valid&(valid.sum(1,keepdims=True)>=13)&ok&levels[0]
    return a,b,a&~b,d


def build(p,levels):
    n=morning(p)
    p.standard=n.signal
    hit=p.close[:,:,1]<p.close[:,:,0]
    shock=starts(p,events(p)[0][2])
    out={}
    for k,m in zip('ABCD',levels):
        e=(lag(block(p,shock&m,5))==1)&hit
        out[k]=replace(n,signal=e,accept=e)
    return out


def rules(p):
    return build(p,strength(p.close[:,:,45]))


def detail(p,b,arr,cfg):
    extra={}
    d=b['D']
    for k in 'ABC':
        x=b[k]
        yes,ref=arr[k]['q']>0,arr['D']['q']>0
        both=yes&ref
        assert np.array_equal(arr[k]['q'][both],arr['D']['q'][both])
        fresh=(x['q']>0)&~p.standard[x['day']+p.first,x['j']]
        halves=[fresh&m for m in (x['day']<p.split,x['day']>=p.split)]
        gain=x['net'][~ref[x['day'],x['j']]].sum()
        miss=d['net'][~yes[d['day'],d['j']]].sum()
        assert gain-miss==x['net'].sum()-d['net'].sum()
        extra[k]=dict(comparison=normalized(scale(p,x),scale(p,d)),
                      new=[m.sum() for m in halves],new_net=[x['net'][m].sum()/100 for m in halves],
                      added=gain/100,missed=miss/100,same=both.sum())
    return extra


def checks(k,s):
    t=s['base']['extra'][k]
    return dict(scaled=min(t['comparison'])>0,novel=min(t['new_net'])>0)


def power(k,s):
    return min(s['extra'][k]['new'])>=10
