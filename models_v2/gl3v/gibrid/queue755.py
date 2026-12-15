"""K758. Count distinct events in each arm. Never look at returns."""
from hashlib import sha256
from functools import lru_cache
import numpy as np
from . import queue753 as f,queue744 as c

FORMS={'L':[0,2,2,2],'C':[0,1,-2,1],'T':[0,-2,0,2]}
SHIFTS=(0,-7,7)


@lru_cache(None)
def table(first,last):
    edges,H,ends=f.calendar(first,last)
    if len(H)!=10*(last-first+3):
        raise ValueError('duplicate holiday')
    if len(edges)!=len(H) or len(ends)!=len(H):
        raise ValueError('duplicate edge')
    result={}
    for t in H:
        for index,step,allowed in ((1,-1,edges),(2,0,H),(3,1,ends)):
            d=t
            if step:
                d+=step
                while d in H or c.weekday(d)>4:
                    d+=step
            if d not in allowed or d in result:
                raise ValueError('overlap')
            result[d]=(t,index)
    return result


def events(dates,k):
    unique=np.unique(dates)
    data=np.zeros((len(unique),3),dtype='<i8')
    data[:,0]=unique
    if len(unique):
        years=(unique-k).astype('datetime64[D]').astype('datetime64[Y]').astype(int)+1970
        rules=table(int(years.min()),int(years.max()))
        for i,v in enumerate(unique):
            data[i,1:]=rules.get(v-k,(0,0))
    return data


def counts(data,form,prefix=''):
    phase=data[:,2]
    action=np.asarray(FORMS[form])[phase]
    out={prefix+'bg':int((phase==0).sum())}
    for side,key,mask in [('plus','ph',action>0),('minus','mh',action<0)]:
        out[prefix+side]=int(mask.sum())
        out[prefix+key]=len(np.unique(data[mask,1]))
    return out


def eligible(d,form):
    keys=['plus','ph']+([] if form=='L' else ['minus','mh'])
    return (d['train']>=22 and d['personal']>0 and min(d['bg'],d['oldbg'])>0
            and min(d[p+k] for p in ('','old') for k in keys)>=2)


def windows(days,start,end,h):
    old=[a[a<start] for a in days]
    block=[a[(a>=start)&(a<=end)] for a in days]
    history=[a[h:] for a in old]
    now=[a[h:] for a in block]
    return history,now


def measure(days,start,end,h,xp):
    history,now=windows(days,start,end,h)
    train=min(map(len,history))
    personal=min(map(len,now))
    if not personal:
        raise ValueError('missing name')
    for shift in SHIFTS:
        past=events(np.concatenate(history),shift)
        active=events(np.concatenate(now),shift)
        sha=sha256(active.tobytes()).hexdigest()
        for form in FORMS:
            d=dict(shift=shift,form=form,train=train,personal=personal,n=sum(map(len,now)),
                   dates=len(active),xp=xp,sha256=sha,**counts(active,form),**counts(past,form,'old'))
            ready=int(eligible(d,form))
            yield dict(**d,ready=ready,joint=ready*xp)
