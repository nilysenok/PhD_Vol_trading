"""K559 independent personal masks and signed order."""
import argparse
from functools import lru_cache
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import krug548 as earlier
from krug548 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,CLOCK_SOURCES,COMPONENT_SOURCES,decomposition,standard,standardize
from krug522 import audit
import rvi470_audit as rvi

OUT=ROOT/'proverka/early_556'
EARLY_APPROVED=False
FINAL_APPROVED=False
PROFILE={};COEF=[];NUMERICAL=[];SOURCES=[];CERT=[]
from scipy.optimize import minimize
import krug555 as prev555
from math import fsum
W=[f'w{j}' for j in range(39)]
FEATURES=W+['order','signal','common','smooth']
PLANS={'U':(), 'J':(39,), 'P5':(40,), 'V5':(39,), 'P22':(40,42), 'V22':(40,41),'P63':(40,),'V63':(40,)}
BASE='H152_P22'

def grid(rows,complete=True):
    assert np.isfinite(rows).all() and (rows>0).all()
    assert rows.index.is_unique and rows.index.is_monotonic_increasing
    date=rows.index.normalize()
    s=rows.loc[(rows.index-date).isin(rvi.GRID)]
    matrix=pd.DataFrame(dict(day=s.index.normalize(),slot=s.index-s.index.normalize(),v=s.to_numpy())).pivot(index='day',columns='slot',values='v')
    values=matrix.reindex(columns=rvi.GRID)
    if not complete:return values
    return values.loc[(values.gt(0)&np.isfinite(values)).all(axis=1)]

def read_rvi(end):
    stop=pd.Timestamp(end)+pd.Timedelta(days=1)
    raw=pq.read_table(rvi.ARCHIVE,columns=['begin','end','close'],filters=[('begin','>=','2014-01-01'),('begin','<',str(stop.date()))]).to_pandas()
    raw['begin']=pd.to_datetime(raw.begin);raw['end']=pd.to_datetime(raw.end)
    assert raw.begin.lt(stop).all() and raw.begin.ge('2014-01-01').all()
    meta=rvi.inspect(raw)
    for path in (ROOT/'proverka/rvi470_INDEPENDENT.csv',ROOT/'rvi470/INVENTORY.csv'):
        table=pd.read_csv(path).set_index('end')
        assert meta['sha256']==table.loc[end,'sha256']
    v=grid(raw[raw.end.lt(raw.begin+pd.Timedelta(minutes=10))].set_index('begin').close.sort_index())
    assert len(v)==meta['full_days']
    SOURCES.append(dict(end=end,ticker='RVI',rows=len(raw),sha256=meta['sha256']))
    return v

def precedence(z,q):
    # Exclusive prefix via trapezoids: the two equal-time terms cancel.
    return (np.cumsum(z,axis=1)*q-np.cumsum(q,axis=1)*z).sum(axis=1)

def derivatives(X,y,w,b,m):
    v=np.einsum('ij,j->i',X,b)
    loss=np.sum(w*(y*np.expm1(-v)+v))+11*((b-m)@(b-m))
    g=np.einsum('ij,i->j',X,w*(1-y*np.exp(-v)),optimize=False)+22*(b-m)
    return loss,g


def projected(X,y,w,b,m):
    g=derivatives(X,y,w,b,m)[1]
    return np.max(abs(b-np.clip(b-g,-1,1)))


def optimize(X,y,w,m):
    if len(y)<22:return np.zeros(X.shape[1]),0.
    r=minimize(lambda b:derivatives(X,y,w,b,m),np.zeros(X.shape[1]),method='L-BFGS-B',
               bounds=[(-1.,1.)]*X.shape[1],jac=True,options=dict(ftol=0.,gtol=1.e-13,maxiter=2000,maxls=100))
    b=r.x
    best=(np.inf,b)
    for _ in range(10):
        _,g=derivatives(X,y,w,b,m)
        pg=np.max(abs(b-np.clip(b-g,-1,1)))
        if pg<best[0]:best=(pg,b)
        if pg<1.e-13:break
        free=~(((b==-1)&(g>0))|((b==1)&(g<0)))
        Xf=X[:,free]
        yy=y*w*np.exp(-np.einsum('ij,j->i',X,b))
        H=np.einsum('ij,ik,i->jk',Xf,Xf,yy)+22*np.eye(free.sum())
        nextb=b.copy();nextb[free]-=np.linalg.solve(H,g[free])
        b=np.clip(nextb,-1,1)
    pg,b=best
    if pg>1.e-9:raise ValueError(('pg failure',len(y),pg))
    return b,pg


def robust(z0,x0):
    mask=np.isfinite(x0)
    z=np.where(mask,np.maximum(z0,0.),0.)
    q=np.where(mask,x0*x0,0.)
    blocks=mask.reshape(-1,5,10).any(axis=2).mean(axis=1)
    nz=z/z.sum(axis=1,keepdims=True)
    A=precedence(nz,q/q.sum(axis=1,keepdims=True))
    deviation=np.zeros(len(A))
    for j in range(5):
        keep=np.arange(50)//10!=j
        z1=z[:,keep];q1=q[:,keep]
        zs=z1.sum(1);qs=q1.sum(1)
        valid=(mask[:,keep].sum(1)>=2)&(zs>0)&(qs>0)
        deviation[~valid]=np.inf
        ab=precedence(z1[valid]/zs[valid,None],q1[valid]/qs[valid,None])
        deviation[valid]+=(ab-A[valid])**2
    return blocks/(1+deviation),blocks,(nz*nz).sum(1),A

def histories(raw,prices,index):
    # Use calendar union solely for addressing. Only observations on d can enter a row for d.
    calendar=pd.DatetimeIndex(raw.date.unique()).sort_values()
    names=sorted(TICKERS);N=len(calendar)
    slot=np.full((N,len(names),50),np.nan)
    mat=np.full((N,len(names),len(FEATURES)-1),np.nan)
    axes={}
    for i,name in enumerate(names):
        own=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date']).sort_values()
        assert own.is_unique
        x=np.diff(np.log(prices[name].reindex(own).to_numpy()),axis=1)
        z=np.diff(np.log(index.reindex(own).to_numpy()),axis=1)
        x=np.ascontiguousarray(x);z=np.ascontiguousarray(z)
        prev=np.vstack([np.full(50,np.nan),z[:-1]])
        f=prev555.summarize(z,prev,x)
        if name=='IRAO':f[own==BAD]=np.nan
        ok=np.isfinite(f).all(axis=1)
        r,blocks,hhi,A=robust(z[ok],x[ok])
        np.testing.assert_allclose(f[ok,16],A,atol=1.e-14,rtol=1.e-12)
        loc=calendar.get_indexer(own);axes[name]=(own,loc)
        ids=loc[ok]
        slot[ids,i]=x[ok]
        mat[ids,i,:19]=np.column_stack([f[ok,:15],r,blocks,hhi,(r>0).astype(float)])
        mat[ids,i,38:40]=np.column_stack([A,r*A])
    for i,name in enumerate(names):
        ok=np.isfinite(mat[:,i,0])
        others=np.delete(mat[ok],i,axis=1)
        avail=np.isfinite(others[:,:,0]);size=avail.sum(1)
        mat[ok,i,19:38]=np.column_stack([size/16,np.nansum(others[:,:,3],axis=1)/16,np.nansum(others[:,:,15],axis=1)/16,avail])
        mat[ok,i,40:42]=np.nansum(others[:,:,38:40],axis=1)/np.maximum(1,size[:,None])
    result={name:(axes[name][0],mat[axes[name][1],i]) for i,name in enumerate(names)}
    COS[id(raw)]=cosines(slot,names,calendar)
    return result

COS={}
def cosine(a,b):
    common=np.isfinite(a)&np.isfinite(b)
    a=np.where(common,a,0.);b=np.where(common,b,0.)
    norm=np.sqrt((a*a).sum(1)*(b*b).sum(1))
    out=np.full(len(a),np.nan)
    np.divide((a*b).sum(1),norm,out=out,where=(common.sum(1)>=2)&(norm>0))
    return out

def cosines(slot,names,dates):
    table={}
    for i,name in enumerate(names):
        for j in range(i):
            table[(names[j],name)]=cosine(slot[:,i],slot[:,j])
    return pd.DataFrame(table,index=dates)
def read_raw(end):
    assert (EARLY_APPROVED and end in rvi.ENDS[:2]) or (FINAL_APPROVED and end in rvi.ENDS[2:])
    earlier.old.EARLY_APPROVED=EARLY_APPROVED;earlier.old.FINAL_APPROVED=FINAL_APPROVED
    raw=earlier.old.read_raw(end)
    refs=pd.read_csv(audit.OUT/'inputs.csv').set_index(['end','ticker'])
    prices={}
    for t in TICKERS:
        file=audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(t+'.parquet')
        rows=audit.read(file,['timestamp','open','close'],end)
        ref=refs.loc[end,t]
        digest=audit.sha(rows)
        assert len(rows)==ref.rows and digest==ref.bar_sha256
        SOURCES.append(dict(end=end,ticker=t,rows=len(rows),sha256=digest))
        prices[t]=grid(rows.set_index('timestamp').close,False)
    PROFILE[id(raw)]=histories(raw,prices,read_rvi(end))
    return raw

def append(raw,q):
    x=np.full((len(q),len(FEATURES)),np.nan)
    dates_d=np.full(len(q),np.datetime64("NaT"),dtype="datetime64[ns]")
    for name,i in q.groupby('ticker').indices.items():
        dates,hist=PROFILE[id(raw)][name]
        stamps=pd.DatetimeIndex(q.date.iloc[i])
        pos=dates.searchsorted(stamps,side='left')-1
        keep=(pos>=1)&q.B.iloc[i].gt(0).to_numpy()
        d=pos[keep];ids=i[keep]
        assert (dates[d-1]<dates[d]).all() and (dates[d]<stamps[keep]).all()
        dates_d[ids]=dates[d].to_numpy()
        x[ids,1:]=hist[d]
        B=q.B.to_numpy()[ids]
        x[ids,0]=np.log(B)
        x[ids,1]=np.log(hist[d,0]/B)
    out=pd.concat([q,pd.DataFrame(x,columns=FEATURES,index=q.index)],axis=1)
    out["d_profile"]=dates_d
    out.attrs["cos_id"]=id(raw)
    return out

def pairs(raw):
    p=earlier.old.pairs(raw)
    ok=p.rv.notna()&p.h.gt(0)
    assert not audit.mismatch(p.target_O[ok]+p.target_I[ok],p.rv[ok]).any()
    return append(raw,p)
def attach(raw,query):return append(raw,earlier.old.attach(raw,query))

def design(values,param):
    return np.column_stack([standardize(x,p) for x,p in zip(values.T,param)])

def subset(X,rule,c):
    out=X[:,[*range(40),*(j+1 for j in PLANS[rule])]]
    if rule=='V5':out[:,-1]*=c
    return out

def cluster(data):
    half={}
    for t,values in data.items():
        v=values[np.isfinite(values)]
        n=len(v)//2
        if n>=22:half[t]=[fsum(v[:n])/n,fsum(v[n:])/(len(v)-n)]
    if not half:return set()
    mid=np.median(list(half.values()),axis=0)
    return {t for t,val in half.items() if np.all(np.asarray(val)>mid)}

def centers(slopes,close):
    def mean(keys):return fsum(slopes[t] for t in keys)/len(keys) if keys else 0.
    def special(keys):
        a,b=keys&close,keys-close
        return (mean(a)+mean(b))/2 if min(len(a),len(b))>=2 else mean(keys)
    allnames=set(slopes)
    m=special(allnames)
    return m,mean(allnames),max((abs(special(allnames-{t})-m) for t in allnames),default=0.)

def design_fit(q):
    values=q[W].to_numpy()
    par=np.array([standard(x) for x in values.T])
    T=design(values,par);center=T.mean(axis=0)
    X=np.column_stack([np.ones(len(q)),T-center,q[FEATURES[39:]].to_numpy()])
    r=q.rv.to_numpy()/q.B.to_numpy()
    den=np.sum(q['order'].to_numpy()**2)
    c=np.sqrt(np.sum(q.signal.to_numpy()**2)/den) if den else 0.
    return (par,center,c,{},0.),X,r

def solve(data,context,first,plans):
    (par,center,c,coeff,maxpg),X,r=data
    key=(context['cut'],context['h'],context['ticker'])
    stored=SHADOW.setdefault(id(coeff),{}) if VERIFY else {}
    for name,m in plans.items():
        ix=subset(X,name,c)
        prior=np.zeros(ix.shape[1]);prior[-1]=m
        if first is not None or (EARLY_APPROVED and REPLAY):
            rec0=(first if first is not None else known()).loc[(*key,name)]
            b=rec0[[f'b{j}' for j in range(ix.shape[1])]].to_numpy(dtype=float)
            pg=projected(ix,r,np.ones(len(r)),b,prior)
            assert rec0.n==len(r)
        else:b,pg=optimize(ix,r,np.ones(len(r)),prior)
        assert np.isfinite(b).all() and np.max(abs(b))<=1 and pg<=1e-9
        maxpg=max(pg,maxpg)
        rec=dict(**context,model=name,n=len(r),pg=pg,m=m,c=c,**{f'b{j}':v for j,v in enumerate(b)})
        file=reference()
        if file is not None:
            row=file.loc[(*key,name)]
            co=row[[f'b{j}' for j in range(len(b))]].to_numpy(dtype=float)
            assert np.max(abs(co))<=1 and row.n==len(r)
            stored[name]=co
            verify=projected(ix,r,np.ones(len(r)),co,prior)
            CERT.append(dict(**context,model=name,n=len(r),pg=pg,reported=row.pg,checked=verify,maxdiff=np.max(abs(b-co)),dc=abs(row.c-c),dm=abs(row.m-m)))
            assert verify<=1e-9 and row.pg<=1.e-9,(*key,name,verify,row.pg)
        COEF.append(rec);coeff[name]=b
    return (par,center,c,coeff,maxpg),X,r
@lru_cache(None)
def known():
    assert EARLY_APPROVED and REPLAY and not FINAL_APPROVED
    return pd.read_csv(ROOT/'proverka/early_556/coef.csv',float_precision='round_trip').drop_duplicates().set_index(['cut','h','ticker','model'],verify_integrity=True).sort_index()

@lru_cache(None)
def reference():
    if not VERIFY:return None
    f=ROOT/('early_556' if EARLY_APPROVED else 'deep_556')/'COEF.csv'
    return pd.read_csv(f,float_precision='round_trip').set_index(['cut','h','ticker','model'],verify_integrity=True).sort_index()

VERIFY=False
REPLAY=False
SHADOW={}
FAIL=[]
COVER=[]

def fit(p,cut,first=None):
    base=earlier.legacy_fit(p,cut)
    eligible=p.tp.lt(cut)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p[eligible&np.isfinite(p[FEATURES]).all(axis=1)].sort_values(['h','ticker','date'])
    assert z.tp.lt(cut).all() and z.date.lt(z.tp).all() and z.d_profile.lt(z.date).all()
    active={};counts={};info={}
    grouped=z.groupby(['h','ticker']).indices
    for h in H:
        jobs={};dates={};slopes={}
        def keyinfo(t):return dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=t)
        for t in TICKERS:
            ids=grouped.get((h,t),[])
            counts[h,t]=len(ids)
            if len(ids)<22:
                for name in PLANS:COEF.append(dict(**keyinfo(t),model=name,n=len(ids)))
                info[h,t]=(0,0,np.nan,np.nan,np.nan)
                continue
            q=z.iloc[ids];dates[t]=pd.DatetimeIndex(q.d_profile)
            assert dates[t].is_unique
            jobs[t]=solve(design_fit(q),keyinfo(t),first,{name:0. for name in list(PLANS)[:6]})
            if np.sum(q.signal.to_numpy()**2)>0:slopes[t]=jobs[t][0][3]['P5'][-1]
        for t,job in jobs.items():
            others={k:s for k,s in slopes.items() if k!=t}
            align={}
            for s in others:
                joint=dates[t].intersection(dates[s]).sort_values()
                align[s]=COS[p.attrs['cos_id']][tuple(sorted([t,s]))].loc[joint].to_numpy()
            close=cluster(align)
            m,v,shift=centers(others,close)
            info[h,t]=(len(close),len(others),m,v,shift)
            active[h,t]=solve(job,keyinfo(t),first,{'P63':m,'V63':v})[0]
    return base,active,counts,info
def decide(q,model):
    legacy,active,counts,_=model
    D=earlier.controls(q,legacy)[1]
    result=np.repeat(D[:,None],8,axis=1)
    available=np.zeros(len(q),bool)
    features=q[FEATURES].to_numpy()
    for key,ids in q.groupby(['h','ticker']).indices.items():
        if key not in active:continue
        use=ids[np.isfinite(features[ids]).all(axis=1)&(q.B.to_numpy()[ids]>0)]
        if not len(use):continue
        params,center,c,coeff,pg=active[key]
        if REPLAY:coeff=SHADOW[id(coeff)]
        X=np.column_stack([np.ones(len(use)),design(features[use,:39],params)-center,features[use,39:]])
        B=q.B.to_numpy()[use]
        v={name:B*np.exp(np.einsum('ij,j->i',subset(X,name,c),b)) for name,b in coeff.items()}
        result[use]=np.column_stack([v['U'],v['J'],v['P5'],v['P22'],v['P63'],v['V5'],v['V22'],v['V63']])
        available[use]=True
        assert np.isfinite(result[use]).all() and (result[use]>0).all()
    return result[:,2:5],D,result[:,0],result[:,1],result[:,5:],available

def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True);rows=[];diagnostics=[];parts=[];leads=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            z=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            for h in H:
                q=z.loc[z.h.eq(h)&z.rv.gt(0)]
                x,D,U,J,v,ok=decide(q,model)
                rates=np.column_stack([q.B,D,J,U,x,v])
                values=loss(q.rv.to_numpy()[:,None],rates)
                scores=pd.DataFrame(values).groupby(q.ticker.to_numpy()).mean().mean()
                for j,k in enumerate(K):
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int((z.h.eq(h)&z.rv.eq(0)).sum()),base=scores[0],model=scores[j+4],delta=scores[j+4]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[3],unbounded=scores[j+7]))
                if block==str(year):
                    for j,rule in zip((1,3,4,5,6),['C','I','P5','P22','P63']):parts.append(dict(branch=branch,h=h,rule=rule,**decomposition(q,rates[:,j])))
                    for t in TICKERS:
                        key=(h,t);available=q.ticker.eq(t).to_numpy()&ok;n=model[2][key]
                        pg=0.
                        if n>=22:
                            coeff,pg=model[1][key][-2:]
                        own=q.ticker.eq(t).to_numpy()
                        close,donors,m63,v63,max_shift=model[3][key]
                        a=q.iloc[np.flatnonzero(available)]
                        leads.append(dict(branch=branch,h=h,ticker=t,n=own.sum(),active=available.sum(),zero=a.w16.eq(0).sum(),mean_r=a.w16.mean(),mean_blocks=a.w17.mean(),mean_peers=16*a.w20.mean(),close=close,donors=donors,m63=m63,v63=v63,max_shift=max_shift))
                        for j,k in enumerate(K):
                            changed=(abs(np.log(x[available,j]/U[available]))>1e-12).sum()
                            diagnostics.append(dict(branch=branch,h=h,ticker=t,k=k,n=n,available=int(available.sum()),changed=changed,pg=pg))
            print('EARLY',branch,block,flush=True)
    for name,table in [('validation',rows),('diagnostics',diagnostics),('decomposition',parts),('stability',leads),('inputs',INPUTS),('sources',SOURCES),('coef',COEF),('cert',CERT)]:
        if table:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False)

@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_556/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def certified_inputs(period):
    assert FINAL_APPROVED and VERIFY
    folder=ROOT/'proverka/fit_556'
    source=pd.read_csv(folder/(period+'_sha.csv'))
    data=pd.DataFrame(SOURCES)
    pd.testing.assert_frame_equal(data[data.end.isin(source.end)].reset_index(drop=True),source,check_exact=True)
    table=pd.read_csv(folder/(period+'.csv'),float_precision='round_trip')
    return table.set_index(['cut','h','ticker','model'],verify_integrity=True).sort_index()

@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_556/REZ.csv').is_file()
    return fit(final_history(period)[1],cutoff,certified_inputs(period) if VERIFY else None)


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
        V,_,_,_,_,effective=decide(q.iloc[idx],registered_model(period,cutoff))
        if not REPLAY:
            for i in idx[effective]:
                COVER.append((period,query.h.iloc[i],query.date.iloc[i],query.ticker.iloc[i],cutoff))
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
def forecasts(period,h,n=556):
    assert FINAL_APPROVED and n==556
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H556_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_556/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):
            delta=abs(p[col].to_numpy()-saved[col].to_numpy())
            assert np.isfinite(delta).all()
            lim=1e-14+1e-12*abs(saved[col].to_numpy())
            for row in np.flatnonzero(delta>lim):
                FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_556/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    global REPLAY
    for attempt in range(2):
        for period in ('full','T2019','extended'):
            for hh in H:
                forecasts(period,hh)
                print('replay' if REPLAY else 'independent',period,hh,len(FAIL),'excesses',flush=True)
        suffix='REPLAY' if REPLAY else 'INDEPENDENT'
        pd.DataFrame(NUMERICAL).to_csv(ROOT/f'proverka/NUMERICS_{suffix}_556.csv',index=False)
        if not REPLAY:
            pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_556.csv',index=False)
            pd.DataFrame(COEF).to_csv(ROOT/'proverka/COEF_556.csv',index=False)
            pd.DataFrame(CERT).to_csv(ROOT/'proverka/KKT_556.csv',index=False)
            pd.DataFrame(SOURCES).to_csv(ROOT/'proverka/GRID_556.csv',index=False)
        if not FAIL:break
        pd.DataFrame(FAIL).to_csv(ROOT/f'proverka/EXCEED_{suffix}_556.csv',index=False)
        assert not REPLAY and VERIFY
        REPLAY=True
        FAIL.clear();NUMERICAL.clear();forecasts.cache_clear()
    assert not FAIL
    previous.metrics.old.RULES[556]=rules
    previous.metrics.audit(556,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[556]=rules;previous.core.binding.retained_baseline(556);previous.metrics.old.rmse_comparison(556)
    for rule in rules:previous.metrics.old.benchmark_tables(556,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_556/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    raw=pd.DataFrame(NUMERICAL)
    raw.to_csv(ROOT/'proverka/NUMERICS_RAW_556.csv',index=False)
    ordered=raw.drop_duplicates()
    assert len(ordered)==27 and not ordered.duplicated(['period','h','k']).any()
    assert ordered.n.sum()==752043 and not FAIL
    ordered.to_csv(ROOT/'proverka/NUMERICS_556.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_556.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_556.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(ROOT/'proverka/COMPONENT_SOURCES_556.csv',index=False)
    print('556 CHANNELS PASS; separate method fallbacks verified',flush=True)



if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');parser.add_argument("--verify",action="store_true");args=parser.parse_args();VERIFY=args.verify
    EARLY_APPROVED=not args.final_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
