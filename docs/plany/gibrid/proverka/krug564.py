"""K567 independent reimplementation, historical access requires explicit stage signal."""
import argparse
import numpy as np
import pandas as pd
import krug562 as previous_audit
from krug562 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition,old
EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_564'
EXTRA={k:tuple(f'u{k}_{i}' for i in range(10 if k==63 else 9)) for k in K}
WK={k:old.W+EXTRA[k] for k in K}
COLS=old.W+sum((EXTRA[k]+(f'x{k}',f't{k}') for k in K),())
STATES={};COEF=[];SOURCES=old.SOURCES

def div(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b>0)

def pack_half(a,b,mask):
    # Compress to the shared, ordered observations before reversing the donor.
    row,col=np.nonzero(mask)
    n=mask.sum(1)
    rank=mask.cumsum(1)[row,col]-1
    pos=div(rank,n[row]-1)
    def total(x):return np.bincount(row,weights=x,minlength=len(a))
    def profile(x):
        val=x[row,col]
        mu=div(total(val),n)
        centered=val-mu[row]
        const=(np.max(np.where(mask,x,-np.inf),axis=1)==np.min(np.where(mask,x,np.inf),axis=1))
        centered[const[row]]=0
        norm=div(centered,total(abs(centered))[row])
        power=div(total(val),np.sqrt(n*total(val*val)))
        return norm,const,power
    x,f,ai=profile(a)
    y,g,aj=profile(b)
    def area(x,y):
        mat=np.zeros_like(a);mat[row,col]=y
        sy=mat.cumsum(1)[row,col]-y
        mat[row,col]=x
        sx=mat.cumsum(1)[row,col]-x
        return total(x*sy-y*sx)
    reverse=np.arange(len(row))+n[row]-1-2*rank
    info=np.column_stack([n,f,g,total(x*y),total(abs(x)*pos),total(abs(y)*pos),area(x,y),area(x,y[reverse])])
    return info,ai,aj

def p5(a,b):
    own=np.isfinite(a);common=own&np.isfinite(b)
    half=own.sum(1)//2
    early=common&(own.cumsum(1)<=half[:,None])
    late=common&(own[:,::-1].cumsum(1)[:,::-1]<=half[:,None])
    ok=(early.sum(1)>=4)&(late.sum(1)>=4)
    if not ok.any():return ok,np.empty((0,10))
    E,ei,ej=pack_half(a[ok],b[ok],early[ok])
    L,li,lj=pack_half(a[ok],b[ok],late[ok])
    Z=(E+L)/2;Z[:,0]/=half[ok]
    return ok,np.column_stack([Z[:,:6],ej*li+ei*lj,ej*li-ei*lj,Z[:,6:]])

def p22(a,b,axis):
    # Rows are recipient-local dates including empty dates, not common-session dates.
    valid=np.isfinite(a)&np.isfinite(b)
    common=valid[1:]&valid[:-1]
    _,left,right=np.intersect1d(axis+10,axis,assume_unique=True,return_indices=True)
    edge=common[:,left]&common[:,right]
    take=edge.sum(1)>=3
    mask=common[take]
    levels=[]
    positive=np.ones(int(take.sum()),bool)
    for arr in [a[1:],a[:-1],b[1:],b[:-1]]:
        energy=np.where(mask,arr[take]**2,0.)
        den=energy.sum(1)
        positive &= den>0
        levels.append(div(energy,den[:,None]))
    aa,ad,bb,bd=levels
    x=aa-ad;y=bb-bd
    total=lambda a,b:np.sum(a*b,1)
    forward=lambda a,b:np.sum(edge[take]*a[:,left]*b[:,right],1)
    A,B=forward(y,x),forward(x,y)
    values=np.column_stack([mask.sum(1),edge[take].sum(1),A+B,total(x,y),total(x,x),total(y,y),
                            forward(x,x),forward(y,y),A-B,forward(bd,x)-forward(x,bd)])
    take[take]=positive
    return np.r_[False,take],values[positive]

def p63terms(L):
    a,b,c=L.T
    f=(a*a-a)*(1-b)*(1-c)
    g=(c*c-c)*(1-b)*(1-a)
    return np.column_stack([a,c,f+g,abs(a-b),abs(b-c),(a-c)*(1-b),f-g,a*b*c])

def triple_stats(table):
    step=pd.Timedelta(minutes=10)
    ok=np.isfinite(table)
    same=ok&ok.shift(-1,freq=step).reindex(ok.index,fill_value=False)&ok.shift(-2,freq=step).reindex(ok.index,fill_value=False)
    same=same.loc[same.sum(1)>=3]
    same=same.loc[same.index.normalize()==(same.index+2*step).normalize()]
    cells=same.to_numpy()
    m=cells.sum(1)
    signs=np.stack([np.where(cells, np.sign(table.reindex(same.index+j*step).to_numpy()),0.) for j in range(3)],axis=2)
    s=signs.sum(1);ss=(signs**2).sum(1)
    result={}
    for i,t in enumerate(table.columns):
        n=m-cells[:,i];eligible=n>=3
        u=signs[eligible,i]
        a=s[eligible]-u;b=ss[eligible]-u**2
        k=n[eligible,None]
        C=(a*a-b)/(k*(k-1))
        vals=np.column_stack([np.ones(len(k)),k/16,1-b.mean(1)/k[:,0],C.mean(1),p63terms(np.maximum(C,0))])
        df=pd.DataFrame(vals,index=same.index[eligible].normalize(),columns=EXTRA[63]+('x63','t63'))
        counts=df.groupby(level=0).size()
        day=df.groupby(level=0).mean()
        day.iloc[:,0]=counts
        result[t]=day.loc[counts>=2]
    return result

def pair_stats(stamps,axis,grid,i):
    a=grid[i];out={}
    for k in [5,22]:
        total=np.zeros((len(a),11))
        for t in sorted(grid):
            if t==i:continue
            use,values=p5(a,grid[t]) if k==5 else p22(a,grid[t],axis)
            total[use,0]+=1
            total[use,1:]+=values
        ok=total[:,0]>=2
        total[ok,1:]/=total[ok,:1];total[:,0]/=16
        out[k]=pd.DataFrame(total[ok],index=stamps[ok],columns=EXTRA[k]+(f'x{k}',f't{k}'))
    return out

def features(ret,dates):
    table=pd.concat(ret,axis=1).sort_index()
    tri=triple_stats(table)
    assert (table.index==table.index.floor('min')).all()
    # A fixed lattice avoids shape changes when a later date gains a new time slot.
    axis=np.arange(0,1440,10)
    if np.any(table.index.minute%10):axis=np.arange(1440)
    profiles={}
    for t in ret:
        days=dates[t];assert days.is_monotonic_increasing and days.is_unique
        index=days.repeat(len(axis))+pd.to_timedelta(np.tile(axis,len(days)),unit='min')
        stacked=table.reindex(index)
        arrays={j:stacked[j].to_numpy().reshape(len(days),len(axis)) for j in ret}
        blocks=pair_stats(days,axis,arrays,t)
        profiles[t]=pd.concat([blocks[5],blocks[22],tri[t]],axis=1).reindex(days)
    return profiles

def read_raw(end):
    old.EARLY_APPROVED=EARLY_APPROVED;old.FINAL_APPROVED=FINAL_APPROVED
    raw=old.read_raw(end)
    refs=pd.read_csv(ROOT/'g006/parts/a558/sources.csv').query('end==@end').set_index('ticker')
    ret={}
    for t in TICKERS:
        file=old.prev.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(t+'.parquet')
        rows=old.prev.audit.read(file,['timestamp','open','close'],end)
        assert old.prev.audit.sha(rows)==refs.loc[t,'sha256']
        ret[t]=previous_audit.returns(rows,t)
    dates={t:v.index for t,v in old.STATES[id(raw)].items()}
    STATES[id(raw)]=features(ret,dates)
    return raw

def enrich(raw,p):
    names=COLS[len(old.W):]
    res=np.full((len(p),len(names)),np.nan)
    for t,ix in p.groupby('ticker').indices.items():
        tab=STATES[id(raw)][t]
        dates=pd.DatetimeIndex(p.date.iloc[ix])
        u=tab.index.searchsorted(dates,side='left')-1
        good=u>=0
        assert (tab.index[u[good]]<dates[good]).all()
        res[ix[good]]=tab[list(names)].to_numpy()[u[good]]
    return pd.concat([p.drop(columns=list(names),errors='ignore'),pd.DataFrame(res,columns=names,index=p.index)],axis=1)

def pairs(raw):return enrich(raw,old.pairs(raw))
def attach(raw,q):return enrich(raw,old.attach(raw,q))

def build(v,job,k):
    cols=list(WK[k])+[f'x{k}',f't{k}']
    use=v[np.isfinite(v[cols]).all(1)]
    job['available'][k]=len(use)
    if len(use)<22 or job['c']<=0:return None
    r=(use.rv.to_numpy()/use.B.to_numpy())/(job['c']+job['d'])
    w=(1+r)/2;z=(r-1)/(1+r)
    return dict(w=w,z=z,source=use[cols].to_numpy())

def fit(p,cut):
    base=old.prev.earlier.legacy_fit(p,cut)
    mask=p.date.ge(START)&p.tp.lt(cut)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p[mask].sort_values(['h','ticker','date']);jobs={};counts={}
    for (h,t),v in z.groupby(['h','ticker']):
        counts[h,t]=len(v)
        job=old.payload(v)
        if job is None:continue
        job.update(co={},available={},data={});jobs[h,t]=job
        for k in K:
            info=build(v,job,k);job['data'][k]=info
            if info is None:continue
            for name in 'PVT':
                table=info['source'];cols=list(range(table.shape[1]-2))
                if name!='V':cols.append(-2 if name=='P' else -1)
                X,param=old.prev.design(table[:,cols])
                M=np.einsum('ij,ik->jk',X,X*info['w'][:,None]);b=np.einsum('ij,i->j',X,info['w']*info['z'])
                beta,err=previous_audit.solve(M,b,0.)
                job['co'][k,name]=(param,beta,err,0.)
                rec=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=t,k=k,model=name,n=job['n'],available=job['available'][k],c=job['c'],d=job['d'],q=job['q'],residual=err,prior=0.)
                rec.update({f'b{j}':a for j,a in enumerate(beta)});COEF.append(rec)
    return base,jobs,counts

def predict(q,model,details=False):
    legacy,jobs,counts=model;D0=old.prev.earlier.controls(q,legacy)[1]
    P=np.repeat(D0[:,None],3,1);T=P.copy();V=P.copy();I0=D0.copy();ok=np.zeros_like(P,dtype=bool);arg=np.zeros((len(q),3,3))
    for key,ids in q.groupby(['h','ticker']).indices.items():
        if key not in jobs:continue
        ids=ids[q.B.to_numpy()[ids]>0];job=jobs[key];c,d=job['c'],job['d'];B=q.B.to_numpy()[ids]
        I0[ids]=B*(c+d);P[ids]=T[ids]=V[ids]=I0[ids,None]
        for j,k in enumerate(K):
            if (k,'P') not in job['co']:continue
            columns=list(WK[k])+[f'x{k}',f't{k}'];x=q[columns].to_numpy()[ids];good=np.isfinite(x).all(1);ii=ids[good]
            ok[ii,j]=True
            for col,(name,dest) in enumerate([('P',P),('V',V),('T',T)]):
                cols=list(range(x.shape[1]-2))
                if name!='V':cols.append(-2 if name=='P' else -1)
                param,beta,_,_=job['co'][k,name]
                Z=old.prev.design(x[good][:,cols],param)[0]
                a=np.einsum('ij,j->i',Z,beta);arg[ii,j,col]=a
                dest[ii,j]=I0[ii]*np.exp(2*np.arcsinh(a))
                assert np.isfinite(dest[ii,j]).all() and (dest[ii,j]>0).all()
    result=(P,D0,I0,T,V,ok)
    return result+(arg,) if details else result

def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=False);rows=[];parts=[];diagnostics=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        cuts=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]+[(str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31'))]
        for block,start,end in cuts:
            model=fit(p,start);query=p[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)]
            for h in H:
                allq=query[query.h.eq(h)];q=allq[allq.rv.gt(0)];X,D0,I0,T,V,ok=predict(q,model)
                rates=np.column_stack([q.B,D0,I0,X,T,V]);scores=pd.DataFrame(loss(q.rv.to_numpy()[:,None],rates)).groupby(q.ticker.to_numpy()).mean().mean()
                for j,k in enumerate(K):rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int(allq.rv.eq(0).sum()),base=scores[0],model=scores[3+j],delta=scores[3+j]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[6+j],unbounded=scores[9+j]))
                if block==str(year):
                    for col,name in [(1,'C'),(2,'I'),(3,'P5'),(4,'P22'),(5,'P63')]:parts.append(dict(branch=branch,h=h,rule=name,**decomposition(q,rates[:,col])))
                    AX,AD,AI,AT,AV,Aok,fl=predict(allq,model,True)
                    for t in TICKERS:
                        own=allq.ticker.eq(t).to_numpy();job=model[1].get((h,t))
                        for j,k in enumerate(K):
                            active=own&Aok[:,j];coeff=np.nan if job is None or (k,'P') not in job['co'] else job['co'][k,'P'][1][-1]
                            rec=dict(branch=branch,h=h,ticker=t,k=k,n=model[2][h,t],eligible=0 if job is None else job['available'][k],available=int(active.sum()),beta=coeff,sign=np.sign(coeff))
                            for name,other in [('changed',AI),('changed_v',AV[:,j]),('changed_t',AT[:,j])]:
                                rec[name]=int((active&(abs(np.log(AX[:,j]/other))>1e-12)).sum())
                            for col,name in enumerate('pvt'):
                                u=abs(fl[active,j,col])
                                rec['outer_'+name]=int((u>=1).sum())
                                rec['max_'+name]=float(np.max(u,initial=0))
                            diagnostics.append(rec)
            print('EARLY564',branch,block,flush=True)
    pd.DataFrame([dict(branch=r['branch'],block=r['block'],h=r['h'],k=r['k'],loss=r['unbounded']) for r in rows]).to_csv(OUT/'unbounded.csv',index=False)
    for name,value in [('validation',rows),('decomposition',parts),('diagnostics',diagnostics),('coef',COEF),('sources',SOURCES)]:pd.DataFrame(value).to_csv(OUT/f'{name}.csv',index=False)

# Final harness uses only independently implemented older metric and D0 auditors.
from functools import lru_cache
INPUTS=old.INPUTS;CLOCK_SOURCES=old.CLOCK_SOURCES;COMPONENT_SOURCES=old.COMPONENT_SOURCES
COVER=[];FAIL=[];NUMERICAL=[];BASE='H152_P22'
@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end);return raw,pairs(raw)
@lru_cache(None)
def registered_model(period,cut):
    model=fit(final_history(period)[1],cut)
    for job in model[1].values():
        for key in ('data','z','D','positive'):job.pop(key,None)
    return model
def levels(raw,p,query,U,period):
    q=attach(raw,old.control.features(raw,query[['ticker','date','h']]))
    X=np.repeat(np.asarray(U,float)[:,None],3,1);ready=np.zeros_like(X,dtype=bool);quarters=q.date.dt.to_period('Q')
    initial=pd.Period('2019Q1' if period=='T2019' else '2017Q1');frozen=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01')
    for quarter in quarters.unique():
        idx=np.flatnonzero(quarters.eq(quarter));cut=frozen if quarter==initial else quarter.start_time
        V,*_=predict(q.iloc[idx],registered_model(period,cut));ok=np.isfinite(V)&(V>0)
        assert np.array_equal(ok.all(1),q.B.iloc[idx].notna().to_numpy())
        X[idx]=np.where(ok,V,X[idx]);ready[idx]=ok
        for i in idx[ok.all(1)]:COVER.append((period,query.h.iloc[i],query.date.iloc[i],query.ticker.iloc[i],cut))
    return X,ready
@lru_cache(None)
def forecasts(period,h,n=564):
    assert FINAL_APPROVED and n==564
    base=previous.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H564_{rule}';p=base.copy();F,B,beta=old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        p['ready564']=ready[:,j]
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_564.csv').exists()
    global previous
    previous=old.load('krug507');rules=('P5','P22','P63')
    import hashlib,time
    def wait(path):
        start=time.monotonic()
        while not path.exists():
            if time.monotonic()-start>1200:raise TimeoutError(str(path))
            time.sleep(3)
    records=[]
    for period in ('full','T2019','extended'):
        for h in H:
            for rule,p in forecasts(period,h).items():
                cols=['x1','x2','x3','b1','b2','b3','B',f'H564_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_564.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H564_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready564.to_numpy()
                wait(DATA/f'krug_564/{name}_{period}_h{h}.parquet')
                saved=old.compact519.read(DATA/f'krug_564/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent564',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_564.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_564.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_564.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_564/CHANNELS.csv')
    previous.metrics.old.RULES[564]=rules
    previous.metrics.audit(564,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[564]=rules;previous.core.binding.retained_baseline(564);previous.metrics.old.rmse_comparison(564)
    for rule in rules:previous.metrics.old.benchmark_tables(564,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_564/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_564.csv',index=False)
    print('PASS independent564 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved;assert EARLY_APPROVED != FINAL_APPROVED
    if EARLY_APPROVED:early()
    else:audit_final()
