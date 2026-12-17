"""Independent state/presence/process rebuild from caller-supplied arrays only."""
from datetime import date,timedelta
from math import fsum,isfinite
import numpy as np
from . import kernel_reference as ref

START=date(2014,1,1)


def history(name,dates,values):
    days=[date.fromisoformat(str(d)) for d in dates]
    raw=list(map(float,values))
    assert len(days)==len(raw) and all(START<=d for d in days)
    assert all(a<b for a,b in zip(days[:-1],days[1:]))
    valid=[isfinite(q) and q>0 and not(name=='IRAO' and d==date(2015,1,20)) for d,q in zip(days,raw)]
    e,a=ref.state(raw,valid)
    return days,raw,valid,e,a


def fit(names,dates,values,cut):
    cut=date.fromisoformat(str(cut));civil=[START+timedelta(days=j) for j in range((cut-START).days)]
    position={d:j for j,d in enumerate(civil)};present=np.zeros((len(civil),17),bool)
    ell=np.full(17,np.nan);counts=np.zeros(17,int);cold=np.zeros(17,int);pairs=[]
    for i,name in enumerate(names):
        d,q,valid,e,a=history(name,dates[i],values[i]);assert all(t<cut for t in d)
        for day in d:present[position[day],i]=True
        if len(q)>=22 and all(valid[-22:]):ell[i]=fsum(q[-22:])/22
        candidate=[]
        if isfinite(ell[i]) and ell[i]>0:
            for j in range(len(d)-1):
                if a[j]>0 and a[j+1]>0 and valid[j+1]:
                    candidate.append((i,d[j+1],int(e[j]),int(a[j]),int(e[j+1]),q[j+1]/ell[i]))
        counts[i]=len(candidate);cold[i]=sum(v==0 for v in a);pairs.extend(candidate)
    active=counts>=22
    result=dict(counts=counts,active=active,ell=ell,state_cold=cold,ready=False)
    try:pi,tw=ref.presence(present,[d.weekday() for d in civil])
    except ValueError:
        result['cold_reason']='PRESENCE_COLD';return result
    result.update(pi=pi,civil_counts=tw)
    if sum(active)<9:result['cold_reason']='PROCESS_COLD';return result
    pairs=[p for p in pairs if active[p[0]]]
    idx,ds,e,a,en,r=map(list,zip(*pairs));w,D=ref.measure(idx,ds)
    result.update(ready=True,kernel=ref.kernel(e,a,en,r,w),pair_i=np.array(idx),
        pair_next_date=np.array(ds,dtype='datetime64[D]'),pair_e=np.array(e),pair_age=np.array(a),
        pair_en=np.array(en),pair_reward=np.array(r),pair_weight=w,pair_D=D,
        filtered_counts=np.bincount(idx,minlength=17))
    return result


def query(model,names,dates,values,axis):
    mu=np.full((len(axis),17,3,3),np.nan);reason=np.ones((len(axis),17),int)
    last=np.full((len(axis),17),np.datetime64('NaT','D'));state=np.full((len(axis),17,2),-1,int)
    if not model['ready']:return dict(mu=mu,reason=reason,last_date=last,state=state)
    vectors=ref.reward_vectors(model['kernel'])
    for i,name in enumerate(names):
        if not model['active'][i]:reason[:,i]=2;continue
        for t,day in enumerate(axis):
            keep=[j for j,d in enumerate(dates[i]) if d<day]
            d,q,valid,e,a=history(name,[dates[i][j] for j in keep],[values[i][j] for j in keep])
            if not d or a[-1]==0:reason[t,i]=3;continue
            last[t,i]=np.datetime64(d[-1],'D');state[t,i]=int(e[-1]),int(a[-1]);reason[t,i]=0
            weekday=date.fromisoformat(str(day)).weekday()
            mu[t,i]=ref.quote(model['kernel'],e[-1],a[-1],model['pi'][i,weekday],model['ell'][i],vectors)
    return dict(mu=mu,reason=reason,last_date=last,state=state)
