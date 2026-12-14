"""K548. Independent composition, sequential calibration and spell survival."""
import argparse
import hashlib
from functools import lru_cache
import numpy as np
import pandas as pd
import krug531 as prior
import krug522 as components
from krug530 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,decomposition,BARS

OUT=ROOT/'proverka/early_545'
EARLY_APPROVED=False
FINAL_APPROVED=False
COLS=['a','b','c','R_control','negative','peers','skip']
MEANS=['flat_mean','return_mean','energy_mean','response_mean']
W=['fast','P22','breadth',*MEANS,'frequency','current_event']
EPISODES={}
FEATURES=['breadth',*MEANS,'frequency','current_event','mean_a',*COLS]
CLOCKS={}
PROFILES={}
CLOCK_SOURCES=[]
SUPPORT=[]
COMPOSITION={}
SPELLS={}
COMPONENT_SOURCES=[]
SIGN_AUDIT=[]


def edges(t,dates,name):
    out={}
    for key,minute in [('start',600),('end',1100)]:
        rows=t.set_index('timestamp').reindex(dates+pd.to_timedelta(minute,unit='min'))
        op,cl,hi,lo,vol=[rows[k].to_numpy(float) for k in ('open','close','high','low','volume')]
        ok=np.isfinite(np.stack([op,cl,hi,lo,vol])).all(axis=0)&(np.minimum.reduce([op,cl,hi,lo])>0)&(vol>0)&(lo<=op)&(lo<=cl)&(op<=hi)&(cl<=hi)
        if name=='IRAO':ok&=dates!=BAD
        out[key+'_ok']=ok
        out[key+'_open']=op
        out[key+'_close']=cl
        if key=='end':
            out['body']=np.full(len(op),np.nan)
            out['body'][ok]=np.log(cl[ok]/op[ok])
            out['flat']=np.where(ok,hi==lo,np.nan)
            out['return']=np.where(ok,(op==cl)&(hi>lo),np.nan)
    return out


def matching_history(j):
    j=np.asarray(j,float);known=np.isfinite(j)
    n=np.cumsum(known);ones=np.cumsum(np.where(known,j,0.))
    q=(ones+1)/(n+2)
    out=[]
    for lag in (1,2):
        previous=np.full(len(j),np.nan)
        previous[lag:]=j[:-lag]
        pair=known&np.isfinite(previous)
        n0=np.cumsum(pair&(previous==0));n1=np.cumsum(pair&(previous==1))
        s0=np.cumsum(np.where(pair&(previous==0),j,0.));s1=np.cumsum(np.where(pair&(previous==1),j,0.))
        diff=(s1+17*q)/(n1+17)-(s0+17*q)/(n0+17)
        out.append(np.where(known,j*diff,np.nan))
    return q,*out


def construct(raw,profile):
    dates=pd.DatetimeIndex(raw.date.unique()).sort_values();T=len(dates)
    body=np.full((T,17),np.nan);flat=body.copy();returned=body.copy();scale=body.copy()
    close=body.copy();opening=body.copy();endok=np.zeros((T,17),bool);startok=endok.copy()
    nextdate=np.full((T,17),np.datetime64('NaT'),dtype='datetime64[ns]')
    axes={};positions={}
    baseline=control.features(raw,raw[['ticker','date']]).B.to_numpy()
    for j,name in enumerate(TICKERS):
        rows=np.flatnonzero(raw.ticker.eq(name));axis=pd.DatetimeIndex(raw.date.iloc[rows]);pos=dates.get_indexer(axis)
        axes[name]=axis;positions[name]=pos;p=profile[name]
        body[pos,j]=p['body'];flat[pos,j]=p['flat'];returned[pos,j]=p['return'];scale[pos,j]=np.sqrt(baseline[rows])
        close[pos,j]=p['end_close'];opening[pos,j]=p['start_open'];endok[pos,j]=p['end_ok'];startok[pos,j]=p['start_ok']
        nextdate[pos[:-1],j]=axis.to_numpy()[1:]
    x=np.full((T,17),np.nan);J=x.copy();prod=np.zeros((T,17));square=prod.copy()
    for d in range(T):
        for i in np.flatnonzero(endok[d]&np.isfinite(scale[d])&(scale[d]>0)):
            donors=np.flatnonzero(endok[d]&(np.arange(17)!=i))
            if len(donors)<12:continue
            x[d,i]=body[d,donors].mean()/scale[d,i]
            e=nextdate[d,i]
            if np.isnat(e) or not np.all(nextdate[d,donors]==e):continue
            end=dates.get_indexer([e])[0]
            if not startok[end,i] or not startok[end,donors].all():continue
            g=(np.log(opening[end,i]/close[d,i])-np.log(opening[end,donors]/close[d,donors]).mean())/scale[d,i]
            J[end,i]=flat[d,i]*(x[d,i]*g>0)
            prod[end,i]=flat[d,i]*x[d,i]*g;square[end,i]=flat[d,i]*x[d,i]**2
    # Strictly e<d for all names, also when a peer has no row at d.
    numerator=np.vstack([np.zeros((1,17)),prod.cumsum(axis=0)[:-1]])
    denominator=17+np.vstack([np.zeros((1,17)),square.cumsum(axis=0)[:-1]])
    beta=numerator/denominator
    plus=np.maximum(beta,0.)**2/(1+beta**2)
    minus=np.minimum(beta,0.)**2/(1+beta**2)
    other=(plus.sum(axis=1)[:,None]-plus)/16
    outputs={};stats={}
    for i,name in enumerate(TICKERS):
        ix=positions[name];xx=x[ix,i];valid=np.isfinite(xx)
        F=flat[ix,i];R=returned[ix,i];U=xx**2/(1+xx**2)
        a=F*U
        signals=np.column_stack([a,a*plus[ix,i],R*U,a*minus[ix,i],a*other[ix,i]])
        signals=pd.DataFrame(signals).rolling(22,min_periods=1).mean().to_numpy()
        averages=np.column_stack([F,R,U,beta[ix,i]/np.sqrt(1+beta[ix,i]**2),a])
        averages[~valid]=np.nan
        averages=pd.DataFrame(averages).rolling(22,min_periods=1).mean().fillna(0.).to_numpy()
        w=pd.Series(valid.astype(float)).rolling(22,min_periods=1).sum().to_numpy()/22
        q,c,skip=matching_history(J[ix,i])
        current=np.where(np.isfinite(J[ix,i]),J[ix,i],q)
        outputs[name]=np.column_stack([w,averages[:,:4],q,current,averages[:,4],
                        signals[:,0],signals[:,1],c,signals[:,2],signals[:,3],signals[:,4],skip])
        last=np.maximum.accumulate(np.where(valid&(a>0),np.arange(len(a)),-1))
        last=np.where(last>=np.arange(len(a))-21,last,-1)
        episode=np.full(len(a),-1,dtype=np.int64)
        has=last>=0
        episode[has]=axes[name].asi8[last[has]]
        stats[name]=dict(date=axes[name],valid=valid,F=F,R=R,J=J[ix,i],episode=episode)
    return outputs,stats


def read_raw(end):
    prior.EARLY_APPROVED=EARLY_APPROVED
    prior.FINAL_APPROVED=FINAL_APPROVED
    raw=prior.read_raw(end)
    pp={}
    for name in TICKERS:
        file=prior.prior.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
        t=prior.prior.audit.read(file,prior.prior.FIELDS,end)
        norm=t.astype({k:'float64' for k in prior.prior.FIELDS[1:]}).copy()
        norm['timestamp']=norm.timestamp.astype('datetime64[ns]')
        norm.insert(0,'ticker',name)
        norm=norm.sort_values('timestamp').reset_index(drop=True)
        sha=prior.prior.audit.sha(norm)
        record=pd.read_csv(ROOT/'deep_530/sources.csv').query('end==@end and ticker==@name').iloc[0]
        assert record.rows==len(norm) and record.sha256==sha
        CLOCK_SOURCES.append(dict(end=end,ticker=name,rows=len(norm),sha256=sha))
        axis=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date'])
        pp[name]=edges(norm,axis,name)
    PROFILES[id(raw)]=pp
    CLOCKS[id(raw)],stats=construct(raw,pp)
    EPISODES[id(raw)]={name:p['episode'] for name,p in stats.items()}
    next_clock=CLOCKS[id(raw)];next_episodes=EPISODES[id(raw)]
    parts=[]
    inventory=pd.read_csv(ROOT/'g006/checks/a522/inputs.csv').set_index(['end','ticker'])
    for name in TICKERS:
        file=components.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
        table=components.audit.read(file,['timestamp','open','close'],end)
        record=inventory.loc[(end,name)]
        assert len(table)==record.rows and components.audit.sha(table)==record.bar_sha256
        part=components.audit.bars(table).rename(columns={'first':'O','inner':'I'})
        parts.append(part[['O','I']].assign(ticker=name).rename_axis('date').reset_index())
        COMPONENT_SOURCES.append(dict(end=end,ticker=name,rows=len(table),sha256=components.audit.sha(table)))
    raw=raw.merge(pd.concat(parts),on=['ticker','date'],how='left',validate='one_to_one')
    assert np.isfinite(raw[['O','I']]).all().all()
    assert not components.audit.mismatch(raw.O+raw.I,raw.rv).any()
    COMPOSITION[id(raw)]=composition_series(raw)
    history=composition_queries(raw,raw[['ticker','date']])
    SPELLS[id(raw)]={}
    for name,index in history.groupby('ticker').indices.items():
        z=history.iloc[index]
        SPELLS[id(raw)][name]=spells(z.Z.to_numpy())
        for row in z.loc[z.Z.abs().le(1e-14)].itertuples():
            SIGN_AUDIT.append(dict(end=end,ticker=name,date=row.date,A=row.A,M=row.M,Z=row.Z))
    # Transfer the old width profile to the enriched raw object.
    CLOCKS[id(raw)]=next_clock
    EPISODES[id(raw)]=next_episodes
    if not FINAL_APPROVED:
        year=int(end[:4]);branch='full' if year==2016 else 'T2019'
        for name,p in stats.items():
            use=p['date'].year==year
            SUPPORT.append(dict(branch=branch,ticker=name,n=int(use.sum()),valid=int(p['valid'][use].sum()),
                flat=int(np.nansum(p['F'][use&p['valid']])),returned=int(np.nansum(p['R'][use&p['valid']])),
                pairs=int(np.isfinite(p['J'][use]).sum()),events=int(np.nansum(p['J'][use]))))
    return raw


def edge_attach(raw,query):
    result=prior.prior.attach(raw,query)
    profiles=CLOCKS[id(raw)]
    episode=np.full(len(query),-1,dtype=np.int64)
    table=np.zeros((len(query),len(FEATURES)))
    table[:,FEATURES.index('frequency')]=.5
    table[:,FEATURES.index('current_event')]=.5
    table[:,[FEATURES.index(c) for c in COLS]]=np.nan
    for name in TICKERS:
        idx=np.flatnonzero(query.ticker.eq(name))
        if not len(idx):continue
        dates=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date'])
        pos=dates.searchsorted(query.date.iloc[idx],side='left')-1
        known=pos>=0
        table[idx[known]]=profiles[name][pos[known]]
        episode[idx[known]]=EPISODES[id(raw)][name][pos[known]]
    result[FEATURES]=table
    result['episode']=episode
    return result


def composition_series(raw):
    result={}
    for name,index in raw.groupby('ticker').indices.items():
        z=raw.iloc[index]
        v=z[['O','I','rv']].copy()
        bad=~np.isfinite(v).all(axis=1)|(v.rv<=0)
        if name=='IRAO':bad|=z.date.eq(BAD)
        v.loc[bad,:]=np.nan
        five=v.rolling(5,min_periods=5).sum()
        seventeen=v.shift(5).rolling(17,min_periods=17).sum()
        total=five.rv+seventeen.rv
        A=five.O/five.rv-seventeen.O/seventeen.rv
        L=pd.DataFrame({'L0':five.O/total,'L1':five.I/total,'L2':seventeen.O/total,'L3':seventeen.I/total})
        result[name]=np.column_stack([A.to_numpy(),L.to_numpy()])
    return result


def composition_queries(raw,query):
    dates=pd.DatetimeIndex(query.date.unique()).sort_values();A=np.full((len(dates),17),np.nan)
    allL=np.full((len(dates),17,4),np.nan)
    for i,name in enumerate(TICKERS):
        axis=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date'])
        pos=axis.searchsorted(dates,side='left')-1;known=pos>=0
        A[known,i]=COMPOSITION[id(raw)][name][pos[known],0]
        allL[known,i]=COMPOSITION[id(raw)][name][pos[known],1:]
    j=pd.Index(TICKERS).get_indexer(query.ticker);d=dates.get_indexer(query.date)
    M=np.full((len(dates),17),np.nan)
    for i in range(17):M[:,i]=np.mean(np.delete(A,i,axis=1),axis=1)
    return query.assign(A=A[d,j],M=M[d,j],Z=A[d,j]-M[d,j],**{f'L{k}':allL[d,j,k] for k in range(4)})


def spells(z):
    z=np.asarray(z,float)
    age=np.zeros(len(z),int);events={}
    previous=0
    for k,value in enumerate(z):
        sign=np.sign(value) if np.isfinite(value) else np.nan
        if k and np.isfinite(z[k-1]) and np.isfinite(value) and age[k-1]>0:
            a=age[k-1]
            events.setdefault(a,[]).append((k,int(np.sign(z[k-1])==sign)))
        if np.isfinite(sign) and sign!=0:
            age[k]=age[k-1]+1 if k and sign==np.sign(z[k-1]) else 1
    table={}
    for a,items in events.items():
        index,survive=np.asarray(items,int).T
        table[a]=(index,np.r_[0,np.cumsum(survive)])
    return np.asarray(z),age,table


def survival(raw,query):
    age=np.zeros(len(query),int);prob=np.full(len(query),.5)
    for name,index in query.groupby('ticker').indices.items():
        dates=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date'])
        history,ages,table=SPELLS[id(raw)][name]
        stops=dates.searchsorted(query.date.iloc[index],side='left')
        for row,stop in zip(index,stops):
            value=query.Z.iloc[row]
            if not np.isfinite(value) or value==0:continue
            previous=history[stop-1] if stop else np.nan
            oldage=ages[stop-1] if stop else 0
            current=oldage+1 if np.isfinite(previous) and np.sign(previous)==np.sign(value) else 1
            age[row]=current
            n=s=0
            if current in table:
                endpoints,sums=table[current];n=np.searchsorted(endpoints,stop,side='left');s=sums[n]
            if np.isfinite(previous) and oldage>0 and oldage==current:
                n+=1;s+=int(np.sign(previous)==np.sign(value))
            prob[row]=(s+1)/(n+2)
    return age,prob


def attach(raw,query):
    result=edge_attach(raw,query)
    c=composition_queries(raw,query)
    result[['A','M','Z','L0','L1','L2','L3']]=c[['A','M','Z','L0','L1','L2','L3']].to_numpy()
    age,prob=survival(raw,c)
    result['age']=age;result['prob']=prob
    result['persistent']=np.where(age>0,result.Z*prob**(result.h+1),0.)
    return result


def pairs(raw):
    q=attach(raw,control.pairs(raw))
    target=raw[['ticker','date','O','I']].rename(columns={'date':'tp','O':'target_O','I':'target_I'})
    q=q.merge(target,on=['ticker','tp'],how='left',validate='many_to_one')
    return q


def estimate(w,s,y):
    mask=np.isfinite(w).all(axis=1)&np.isfinite(s)
    p=w.shape[1]
    if not mask.any():return np.zeros(2*p+3)
    a=w[mask];b=s[mask]
    means=a.mean(axis=0);center=b.mean()
    Z=a-means
    gram=np.array([[np.sum(Z[:,j]*Z[:,k]) for k in range(p)] for j in range(p)])
    rhs=np.array([np.sum(Z[:,j]*(b-center)) for j in range(p)])
    beta=np.linalg.solve(gram+22*np.eye(p),rhs)
    z=b-center-(Z*beta).sum(axis=1)
    g=prior.prior.estimate(z,y[mask])
    return np.array([len(z),*means,center,*beta,g])


def apply(q,models,columns,signal):
    idx=pd.Index(H).get_indexer(q.h),pd.Index(TICKERS).get_indexer(q.ticker)
    info=models[idx]
    p=len(columns)
    means=info[:,1:1+p]
    center=info[:,1+p]
    beta=info[:,2+p:2+2*p]
    gamma=info[:,-1]
    W=q[columns].to_numpy();s=q[signal].to_numpy()
    ok=np.isfinite(W).all(axis=1)&np.isfinite(s)
    delta=np.where(ok,gamma*(s-center-((W-means)*beta).sum(axis=1)),0.)
    return delta,ok


def projection(W,s):
    n,p=W.shape
    if not n:return np.zeros(2*p+4)
    center=s.mean();means=W.mean(axis=0);Z=W-means
    gram=np.array([[np.sum(Z[:,j]*Z[:,k]) for k in range(p)] for j in range(p)])
    rhs=np.array([np.sum(Z[:,j]*(s-center)) for j in range(p)])
    beta=np.linalg.solve(22*np.eye(p)+gram,rhs)
    residual=s-center-(Z*beta).sum(axis=1)
    scale=0. if np.all(s==s[0]) else np.sqrt(np.mean(residual**2))
    active=(n>=22)&(scale>0)
    return np.array([n,*means,center,*beta,scale,float(active)])


def project(W,s,info):
    p=W.shape[1]
    mean=info[:,1:p+1];center=info[:,p+1];beta=info[:,p+2:2*p+2]
    scale=info[:,-2];active=info[:,-1].astype(bool)
    ok=np.isfinite(W).all(axis=1)&np.isfinite(s)
    residual=s-center-((W-mean)*beta).sum(axis=1)
    value=np.zeros(len(s))
    use=ok&active
    value[use]=np.tanh(residual[use]/scale[use])
    return value,ok


RESPONSE_CALLS=[]
CALL_TAG=""

def response(v,r,weights,eligible):
    def record(value):
        sumwr=float(np.sum(weights*r));old=0. if sumwr==0 else value
        payload=np.column_stack([v,r,weights]).astype('<f8').tobytes()
        RESPONSE_CALLS.append(dict(cutoff=CALL_TAG,n=len(v),eligible=bool(eligible),sumwr=sumwr,sumwv=float(np.sum(weights*v)),
            value=value,legacy=old,legacy_branch=bool(eligible and sumwr==0),changed=bool(value!=old),sha256=hashlib.sha256(payload).hexdigest()))
        return value
    if not eligible:return record(0.)
    def gradient(g):return np.sum(weights*v*(1-r*np.exp(-g*v)))+22*g
    if gradient(-1)>=0:return record(-1.)
    if gradient(1)<=0:return record(1.)
    lo,hi=-1.,1.
    for _ in range(54):
        mid=(lo+hi)/2
        if gradient(mid)>0:hi=mid
        else:lo=mid
    return record((lo+hi)/2)


def date_target(tp,names,r,v):
    table=pd.DataFrame(dict(tp=tp,name=names,r=r,v=v))
    grouped=table.groupby('tp',sort=True)
    n=grouped.name.transform('nunique').to_numpy()
    mean=grouped.r.transform('mean').to_numpy()
    use=(n>=2)&(mean>0)&np.isfinite(mean)&np.isfinite(v)&np.isfinite(r)
    rr=r[use]/mean[use]
    return use,rr,1/n[use],int(table.loc[use,'tp'].nunique())


def episode_weights(episode):
    use=episode>=0
    unique,inverse,counts=np.unique(episode[use],return_inverse=True,return_counts=True)
    weights=np.zeros(len(episode));weights[use]=1/counts[inverse]
    return weights,len(unique)


CW=['L0','L1','L2','L3','M']


def standard(x):
    if not len(x):return np.array([0.,0.])
    return np.array([x.mean(),0. if np.all(x==x[0]) else np.sqrt(np.mean((x-x.mean())**2))])


def standardize(x,param):
    return np.tanh((x-param[0])/param[1]) if param[1]>0 else np.zeros(len(x))


def fit(p,cutoff):
    base=prior.prior.fit(p,cutoff)
    use=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    z=p.loc[use&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))]
    C=prior.prior.predict(z,base)[0][:,1]
    width=np.zeros((3,17,7))
    for (h,name),i in z.groupby(['h','ticker']).indices.items():
        width[H.index(h),TICKERS.index(name)]=estimate(z[['fast','P22']].to_numpy()[i],z.breadth.to_numpy()[i],z.rv.to_numpy()[i]/C[i])
    correction,_=apply(z,width,['fast','P22'],'breadth');D=C*np.exp(correction)
    complete=np.isfinite(z[CW+['Z','persistent','target_O','target_I']]).all(axis=1).to_numpy()
    data=z.loc[complete];dd=D[complete]
    counts=np.zeros((3,17),int);alpha=np.full((3,17),.5);cal=np.zeros((3,17,5,3))
    proj=np.zeros((3,17,2,2*len(CW)+4));gamma=np.zeros((3,17,3))
    for (h,name),i in data.groupby(['h','ticker']).indices.items():
        hi=H.index(h);ni=TICKERS.index(name);q=data.iloc[i];n=len(q);counts[hi,ni]=n
        yy=q.rv.to_numpy();baseD=dd[i]
        alpha[hi,ni]=((q.target_O.to_numpy()/baseD).sum()+11)/((yy/baseD).sum()+22)
        if n<22:continue
        U=baseD.copy()
        for j,c in enumerate(CW):
            param=standard(q[c].to_numpy());v=standardize(q[c].to_numpy(),param)
            g=response(v,yy/U,np.ones(n),True)
            cal[hi,ni,j]=[*param,g];U*=np.exp(g*v)
        for j,c in enumerate(['Z','persistent']):proj[hi,ni,j]=projection(q[CW].to_numpy(),q[c].to_numpy())
        vv,_=project(q[CW].to_numpy(),q.Z.to_numpy(),np.repeat(proj[hi,ni,0][None,:],n,axis=0))
        pp,_=project(q[CW].to_numpy(),q.persistent.to_numpy(),np.repeat(proj[hi,ni,1][None,:],n,axis=0))
        gamma[hi,ni,0]=response(vv,yy/U,np.ones(n),True)
        gamma[hi,ni,1]=response(vv,q.target_I.to_numpy()/((1-alpha[hi,ni])*U),np.ones(n),True)
        gamma[hi,ni,2]=response(pp,yy/U,np.ones(n),True)
    return base,width,counts,alpha,cal,proj,gamma


def predict(q,model):
    base,width,counts,alpha,cal,proj,gamma=model
    C=prior.prior.predict(q,base)[0][:,1]
    correction,_=apply(q,width,['fast','P22'],'breadth');D=C*np.exp(correction)
    idx=pd.Index(H).get_indexer(q.h),pd.Index(TICKERS).get_indexer(q.ticker)
    valid=np.isfinite(q[CW+['Z']]).all(axis=1).to_numpy()
    U=D.copy()
    for j,c in enumerate(CW):
        param=cal[idx][:,j];x=q[c].to_numpy();v=np.zeros(len(q));use=valid&(param[:,1]>0)
        v[use]=np.tanh((x[use]-param[use,0])/param[use,1])
        U*=np.exp(np.where(valid,param[:,2]*v,0.))
    v,_=project(q[CW].to_numpy(),q.Z.to_numpy(),proj[idx][:,0])
    p,_=project(q[CW].to_numpy(),q.persistent.to_numpy(),proj[idx][:,1])
    shifts=gamma[idx]*np.column_stack([v,v,p]);shifts[~valid]=0.
    part=alpha[idx]
    value=np.column_stack([U*np.exp(shifts[:,0]),U*(part+(1-part)*np.exp(shifts[:,1])),U*np.exp(shifts[:,2])])
    value[~valid]=D[~valid,None]
    change=np.log(value/U[:,None])
    return value,C,U,np.repeat(valid[:,None],3,axis=1),change


def control_D(q,model):
    C=prior.prior.predict(q,model[0])[0][:,1];correction,_=apply(q,model[1],['fast','P22'],'breadth')
    return C*np.exp(correction)


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[];parts=[];placebos=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        p=pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            z=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            for h in H:
                q=z.loc[z.h.eq(h)&z.rv.gt(0)]
                x,c,i,ok,change=predict(q,model)
                rates=np.column_stack([q.B,c,i,x])
                values=loss(q.rv.to_numpy()[:,None],rates)
                base,common,personal,*m=pd.DataFrame(values).groupby(q.ticker.to_numpy()).mean().mean().tolist()
                for j,k in enumerate(K):
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),
                        zeros=int((z.h.eq(h)&z.rv.eq(0)).sum()),base=base,model=m[j],delta=m[j]-base,
                        control=common,v0=float(pd.DataFrame(loss(q.rv.to_numpy()[:,None],np.column_stack([q.B,c,control_D(q,model),x]))).groupby(q.ticker.to_numpy()).mean().mean().iloc[2]),diagonal=personal))
                if block==str(year):
                    for j,rule in enumerate(['C','I','P5','P22','P63']):
                        out=decomposition(q,rates[:,j+1])
                        np.testing.assert_allclose(out['total'],[common,personal,*m][j],rtol=1e-13,atol=1e-14)
                        parts.append(dict(branch=branch,h=h,rule=rule,**out))
                    for r,ticker in enumerate(TICKERS):
                        for j,k in enumerate(K):
                            use=q.ticker.eq(ticker).to_numpy();hi=H.index(h)
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=int(model[2][hi,r]),
                                alpha=model[3][hi,r],gamma=model[6][hi,r,j],
                                available=int(ok[use,j].sum()),changed=int((abs(change[use,j])>1e-12).sum())))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(parts).to_csv(OUT/'decomposition.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(OUT/'sources.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(OUT/'component_sources.csv',index=False)
    pd.DataFrame(SIGN_AUDIT,columns=['end','ticker','date','A','M','Z']).to_csv(OUT/'near_zero_Z.csv',index=False)
    pd.DataFrame(SUPPORT).to_csv(OUT/'support.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_545/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_545/REZ.csv').is_file()
    return fit(final_history(period)[1],cutoff)


def levels(raw,p,query,U,period):
    q=attach(raw,control.features(raw,query[['ticker','date','h']]))
    X=np.repeat(np.asarray(U,float)[:,None],3,axis=1)
    ready=np.zeros_like(X,dtype=bool)
    quarters=q.date.dt.to_period('Q')
    initial=pd.Period('2019Q1' if period=='T2019' else '2017Q1')
    frozen=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01')
    for quarter in quarters.unique():
        idx=np.flatnonzero(quarters.eq(quarter))
        cutoff=frozen if quarter==initial else quarter.start_time
        V,_,_,_,_=predict(q.iloc[idx],registered_model(period,cutoff))
        ok=np.isfinite(V)&(V>0)
        assert np.array_equal(ok.all(axis=1),q.B.iloc[idx].notna().to_numpy())
        X[idx]=np.where(ok,V,X[idx])
        ready[idx]=ok
    return X,ready


NUMERICAL=[]
def mixture(base,X,ready,j):
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    F=(base.C*(base.M*(.75*U+.25*X[:,j])+base.D)).to_numpy()
    F[~ready]=base[BASE].to_numpy()[~ready]
    beta=np.zeros_like(X)
    beta[ready,j]=.25*base.C.to_numpy()[ready]*base.M.to_numpy()[ready]
    B=np.log(F/base[BASE].to_numpy())
    return F,B,beta


@lru_cache(None)
def forecasts(period,h,n=545):
    assert FINAL_APPROVED and n==545
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H545_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_545/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_545/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[545]=rules
    previous.metrics.audit(545,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[545]=rules;previous.core.binding.retained_baseline(545);previous.metrics.old.rmse_comparison(545)
    for rule in rules:previous.metrics.old.benchmark_tables(545,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_545/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_545.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_545.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_545.csv',index=False)
    pd.DataFrame(RESPONSE_CALLS).to_csv(ROOT/'proverka/RESPONSE_CALLS_545.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(ROOT/'proverka/COMPONENT_SOURCES_545.csv',index=False)
    pd.DataFrame(SIGN_AUDIT,columns=['end','ticker','date','A','M','Z']).to_csv(ROOT/'proverka/NEAR_ZERO_Z_545.csv',index=False)

    print('545 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
