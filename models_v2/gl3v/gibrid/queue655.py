"""K658. Causal regime and blockwise estimates."""
import numpy as np
from . import pool655 as pool
from .joint614 import BREAK
from .queue654 import CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,split,cosine,panel_data


def states(axis,raw,days,xp1):
    if (axis[1:]<=axis[:-1]).any() or np.isinf(raw).any() or (raw<0.).any():
        raise ValueError('calendar')
    j=axis.searchsorted(days)-1
    d=np.full(len(days),np.datetime64('NaT','D'))
    d[j>=0]=axis[j[j>=0]]
    if np.any(d>=days):
        raise ValueError('time')
    z=np.full(xp1.shape,-1,int)
    use=(j>=0)&(d!=BREAK)
    a=raw[j[use]]
    rv,excess=a[:,:,0],a[:,:,1]
    valid=np.all((rv>0.)&np.isfinite(a).all(axis=2)&(excess<=rv),axis=1)
    current=2*(excess>0.)+((rv-excess)>xp1[use])
    z[use]=np.where(valid[:,None],current,-1)
    return z,d


def extract(axis,raw,days,xp1):
    stop=axis.searchsorted(days[-1])
    z,d=states(axis[:stop],raw[:stop],days,xp1)
    for n in (1,len(days)):
        end=axis.searchsorted(days[n-1])
        old,earlier=states(axis[:end],raw[:end],days[:n],xp1[:n])
        np.testing.assert_array_equal(old,z[:n])
        np.testing.assert_array_equal(earlier,d[:n])
    return z,d


def sample(names,days,z,y,tp,xp,axis,raw):
    use=admissible(names,y,tp)&(z>=0)
    i,k=np.where(use)
    pos=axis.searchsorted(tp[use])
    if not np.array_equal(axis[pos],tp[use]) or not np.array_equal(raw[pos,k,0],y[use]):
        raise ValueError('label')
    j=raw[pos,k,1]
    parts=np.stack((np.ones(len(i)),j>0.,j/xp[use],(y[use]-j)/xp[use]),axis=1)
    if not np.isfinite(parts).all() or (parts<0.).any():
        raise ValueError('parts')
    return days[i],tp[use],k,z[use],z[i,(k+1)%17],parts


def training(archive,cut):
    if archive:
        data=tuple(np.concatenate(x) for x in zip(*archive))
    else:
        d=np.empty(0,'datetime64[D]')
        i=np.empty(0,int)
        data=d,d,i,i,i,np.empty((0,4))
    s,v,ids,z,alt,parts=data
    if np.isnat(v).any() or np.any(s>=v) or np.any(v>=cut):
        raise ValueError('maturity')
    model=pool.hierarchy(data)
    local=model[0]
    fields=dict(days=len(np.unique(s)),minRows=int(local[:,0,0].min()),
                minStates=int((local[:,1:,0]>0).sum(axis=1).min()),
                minPos=int(local[:,0,1].min()),minZero=int((local[:,0,0]-local[:,0,1]).min()))
    fields['history']=int(fields['days']>=22 and fields['minRows']>=22
                          and fields['minStates']>=2 and min(fields['minPos'],fields['minZero'])>=1)
    return data,model,fields


def check(data,model,fields):
    s,v,ids,z,alt,parts=data
    actions=np.clip(pool.steps(model[-1],ids,z,alt),-.5,.5)
    n=np.bincount(ids,minlength=17)
    for a,key in enumerate(CHANNELS):
        row=dict(fields,signal=key)
        good=bool(row['history'])
        for k,mode in enumerate(MODES):
            x=actions[:,a,k]
            varying=np.array([t>1 and np.ptp(x[ids==i])>1.e-12 for i,t in enumerate(n)])
            row['min'+mode]=int((n*varying).min())
            good &= bool(varying.all())
            centered=x-(np.bincount(ids,weights=x,minlength=17)/np.maximum(n,1))[ids]
            if mode=='R':
                ref=centered
            else:
                different=(abs(x-actions[:,a,0])>1.e-12).any()
                c=cosine(ref,centered)
                row['different'+mode]=int(different)
                row['cosine'+mode]=c
                good &= bool(different and c<1.-1.e-12)
        yield row,good


def issue(names,archive,cut,z,base):
    data,(local,donor,root,levels),info=training(archive,cut)
    params=[]
    for i,name in enumerate(names):
        for k in range(5):
            item=dict(ticker=name,state=k-1,last=str(data[1].max()) if len(data[1]) else '',**info)
            for family,values in [('local',local),('donor',donor)]:
                item.update({family+c:v for c,v in zip('NKTU',values[i,k])})
            for label,values in [('root',root[i])]+[(k0,v[i,k]) for k0,v in levels.items()]:
                item.update({label+c:v for c,v in zip('pac',values)})
            params.append(item)
    use=(z>=0)&bool(info['history'])
    i,k=np.where(use)
    b=np.zeros((*z.shape,3,6))
    b[use]=pool.steps(levels,k,z[use],z[i,(k+1)%17])
    raw=b.copy()
    b=np.clip(b,-.5,.5)
    features=np.concatenate((b.reshape(*z.shape,18),(z>=0)[...,None]),axis=2)
    pred=dict(base)
    for j,key in enumerate(MODELS):
        pred[key]=base['XP']/(1.+features[:,:,j])
    if tuple(pred)!=RULES or any(not (np.isfinite(x)&(x>0.)).all() for x in pred.values()):
        raise ArithmeticError('forecast')
    return pred,params,features,raw.reshape(*z.shape,18),levels,use


def diagnostic(z,levels,active,sample):
    s,v,ids,state,_,parts=sample
    if not active.any():
        return
    for model in 'RG':
        p,a,c=levels[model][ids,state+1].T
        event,mass,bg=parts[:,1:].T
        seen=event>0.
        yield dict(model=model,n=len(s),positive=int(seen.sum()),alerts=int((p>=.5).sum()),
            false_alert=int(((p>=.5)&~seen).sum()),brier=np.mean((p-event)**2),
            mark=np.mean(abs(a[seen]-mass[seen])) if seen.any() else np.nan,
            background=np.mean(abs(c-bg)))
