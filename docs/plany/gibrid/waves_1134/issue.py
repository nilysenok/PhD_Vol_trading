"""Fit on strictly past raw facts, then issue a physically recomputed forecast at every cut."""
from collections import defaultdict
import numpy as np
from ..waves_884.experiment import compare, io, require, schedule, source
from .input import development, train, START_DAY, OLD
from . import physical as p, verify, verify_fit

H=(1,5,22)


def compare_all(a,b,tol=1e-10):
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),'PAIR_DOMAIN')
    gap=float(np.max(abs(a-b)))
    require(gap<tol,('PAIR',gap))
    return gap


def fit(cut,theta,vals,keys):
    before=cut.cut-START_DAY
    ypast=vals[:before].copy()
    s,y=train(ypast,keys[:before])
    args=theta,cut.location,cut.pi,ypast,START_DAY,s,y
    u,coef=p.fit(*args)
    v,coeff=verify_fit.fit(*args)
    peak=max(compare_all(coef,coeff),compare_all(u,v))
    # Report actual past scores at the changed parameters, including adverse moves.
    trainargs=(cut.location,cut.pi,ypast,START_DAY,s)
    a=p.predict(np.vstack([theta,u]),*trainargs)
    b=verify.predict(np.vstack([theta,v]),*trainargs)
    da,dr=compare(a,b,'FIT_FORECAST')
    valid=y>0
    ratio=np.where(valid,y/a,1.)
    loss=np.sum(ratio-1-np.log(ratio),axis=1)/valid.sum(0)
    scores=loss.mean(axis=1)
    return u,v,dict(cut=cut.cut,days=len(s),support=valid.sum(0).tolist(),
                    scores=scores.tolist(),coef=coef.tolist(),max_fit=peak,
                    fit_pred=max(da,dr),last_input=cut.cut-1,theta_sha=io.values_hash(theta),
                    new_sha=io.values_hash(u),past=cut.past_digest)


def raw_forecasts(group,models,dates):
    pre,theta,rv,keys=group
    u,v=models[:2]
    s=dates.astype(int)
    # No fact on or after final morning. Native label availability is never an issue signal.
    crop=rv[:s[-1]-START_DAY]
    args=pre.location,pre.pi,crop,START_DAY,s
    a=p.predict(np.vstack([theta,u]),*args)
    b=verify.predict(np.vstack([theta,v]),*args)
    errors=[compare(a,b,'UPDATE')]
    m=len(s)//2
    past=crop[:s[m-1]-START_DAY].copy()
    fake=crop.copy()
    fake[s[m-1]-START_DAY:]=.003
    for func,j,expected in [(p.predict,u,a),(verify.predict,v,b)]:
        for alt,ax in [(past,s[:m]),(fake,s)]:
            check=func(np.vstack([theta,j]),pre.location,pre.pi,alt,START_DAY,ax)
            errors.append(compare(check[:,:m],expected[:,:m],'FUTURE'))
    return a,b,max(map(max,errors))


def alignment(rv,keys,dates,y,v,h):
    # After locking, reconcile the h-th personal session and label, retaining invalid keys.
    for i in range(17):
        z=np.flatnonzero(keys[:,i])+START_DAY
        j=np.searchsorted(z,dates.astype(int))
        valid=y[:,i]>0
        pos=j[valid]+h
        np.testing.assert_array_equal(z[j[valid]],dates.astype(int)[valid])
        np.testing.assert_array_equal(z[pos],v[valid,i].astype(int))
        np.testing.assert_allclose(rv[z[pos]-START_DAY,i],y[valid,i],rtol=1e-10,atol=1e-14)


def release():
    domain,files,groups=development()
    history=defaultdict(list)
    second=defaultdict(list)
    trained={}
    packets={}
    locks={}
    details={}
    entries={}
    for title,(pre,theta,rv,keys) in groups.items():
        if pre.cache_key not in trained:
            trained[pre.cache_key]=fit(pre,theta,rv,keys)
        training=trained[pre.cache_key]
        require(training[2]['past']==pre.past_digest and training[2]['theta_sha']==io.values_hash(theta),'REUSE')
        records=[]
        for h in H:
            key=title+'_'+str(h)
            meta=schedule()[key]
            x,s,y,v=source.read(key,meta,domain[0][key],*domain[1:])
            origin=files[key]
            require(origin['fit_prefix_key']==pre.cache_key,key)
            with np.load(OLD/origin['file'],allow_pickle=False) as past:
                np.testing.assert_array_equal(s,past['s'])
                np.testing.assert_array_equal(past['rules'],['DYN842_D','DYN842_J'])
                j=past['forecasts'][1]
            records.append((key,meta,x,s,y,v,j))
        require(all(np.array_equal(item[3],s) for item in records),'EQUAL_GRID')
        a,b,raw_error=raw_forecasts(groups[title],training,s)
        details[title]=dict(prefix=pre.cache_key,raw_error=raw_error)
        for k,(key,meta,x,s,y,v,j) in enumerate(records):
            original=compare(a[0,:,:,k],j,'UNTOUCHED_842')
            branch=meta['tag'],meta['h']
            hist,backup=history[branch],second[branch]
            expect=(int(str(meta['cut'])[:4])-2015)*4+(int(str(meta['cut'])[5:7])-1)//3
            require(len(hist)==len(backup)==expect,'HISTORY')
            first=(a[1:,:,:,k],j,x['L_J'],x['XP'])
            other=(b[1:,:,:,k],j,x['L_J'],x['XP'])
            cand=p.combine(*first,hist)
            alt=verify_fit.combine(*other,backup)
            require(cand.shape==(50,len(s),17),'ALL50')
            da,dr=compare(cand,alt,key)
            mid=len(s)//2
            for func,src,past,expected in [(p.combine,first,hist,cand),(verify_fit.combine,other,backup,alt)]:
                partial=func(src[0][:,:mid],*(r[:mid] for r in src[1:]),past)
                compare(partial,expected[:,:mid],'PREFIX')
                poisoned=[item.copy() for item in src]
                for col,arr in enumerate(poisoned):
                    arr[...,mid:,:]*=1.26+col
                compare(func(*poisoned,past)[:,:mid],expected[:,:mid],'POISON')
            for arr in (cand,alt):
                arr.setflags(write=False)
            packets[key]=(x,y,v,cand,alt)
            entries[key]=(rv,keys,s,y,v,meta['h'])
            locks[key]=dict(labels=io.values_hash(y),forecasts={str(1134+i):io.values_hash(z) for i,z in enumerate(cand)},
                            prefix=pre.cache_key,history=len(hist),abs=da,rel=dr,
                            parent=max(original),raw=raw_error,
                            weight=[p.weights(hist,flag).tolist() for flag in [False,True]])
            if 'Q' in meta['block']:
                valid=y>0
                require(np.all(v[valid]<=meta['end']) and (s>=meta['cut']).all(),'QUARTER_END')
                hist.append((*first,y))
                backup.append((*other,y))
        print('ISSUE',title,flush=True)
    require(len(packets)==54 and len(trained)==13,'UNIQUE')
    return packets,locks,dict(scopes=details,training={k:v[2] for k,v in trained.items()}),entries
