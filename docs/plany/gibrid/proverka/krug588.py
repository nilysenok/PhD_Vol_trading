"""Independent K591, relative transfer preserving the anchor; no author implementation."""
from math import fsum
import argparse,hashlib,subprocess
import numpy as np
import pandas as pd
import krug558 as origin
import krug572 as previous
from krug572 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition
EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_588_repeat'
STATES={};BITS=[];COEF=[];SOURCES=[];BAR_SOURCES=[];PAST_BARS={}
FIELDS=('x5','x22','x63','t5','t22','t63','N1','N2')
CARD_SHA=hashlib.sha256(subprocess.check_output(['git','show','aaacf43c0:docs/plany/gibrid/kartochki/K591_krug588.md'],cwd=ROOT)).hexdigest()



import krug583 as quote_origin
FIELDS=('x5','x22','x63','t5','t22','t63','N1','N2','A5','A22')

def window_bits(rv,post):
    R=[int(v) for v in rv];Q=[int(v) for v in post]
    assert len(R)==len(Q)==22 and min(R+Q)>=0
    W,O=sum(R[-5:]),sum(R[:-5])
    if W<=0 or O<=0:return None
    t=int(17*W>5*O)
    d=[b-a for a,b in zip(R,R[1:])]
    x=int(sum(v*abs(v) for v in d)>0)
    p=int(sum(Q[-5:])*O>sum(Q[:-5])*W)
    return t,x,p

def personal_features(source,rows):
    source=source.sort_values('date');dates=pd.DatetimeIndex(source.date)
    assert dates.is_unique and dates.is_monotonic_increasing
    quotes=quote_origin.daily_quote(rows).reindex(dates)
    rv=source.rv.to_numpy(float);post=quotes.Q.to_numpy(float)
    good=np.isfinite(rv)&(rv>0)&np.isfinite(post)&(post>=0)
    good &= ~((source.ticker.to_numpy()=='IRAO')&(dates==BAD))
    R=np.zeros(len(dates),object);Q=R.copy()
    R[good]=[int(v) for v in np.rint(1e12*rv[good])]
    Q[good]=[int(v) for v in np.rint(1e12*post[good])]
    out=np.full((len(dates),len(FIELDS)),np.nan)
    for i in range(21,len(dates)):
        use=slice(i-21,i+1)
        if not good[use].all():continue
        bits=window_bits(R[use],Q[use])
        if bits is None:continue
        t,x,p=bits
        out[i]=[x,p,np.nan,t,t,t,22,22,float(np.mean(rv[i-4:i+1])),float(np.mean(rv[use]))]
    return pd.DataFrame(out,index=dates,columns=FIELDS)

def append(state,q):
    out=np.full((len(q),len(FIELDS)),np.nan);src_date=np.full(len(q),np.datetime64('NaT'),dtype='datetime64[ns]')
    dates=pd.DatetimeIndex(q.date)
    # Each donor is looked up on its own observed axis strictly before the query.
    donors={}
    for ticker,tab in state.items():
        axis=pd.DatetimeIndex(tab.index);loc=axis.searchsorted(dates,side='left')-1
        v=np.full((len(q),2),np.nan);ok=loc>=0
        v[ok]=tab[['t5','x5']].to_numpy()[loc[ok]];donors[ticker]=v
    for ticker,ix in q.groupby('ticker').indices.items():
        tab=state[ticker];axis=pd.DatetimeIndex(tab.index);loc=axis.searchsorted(dates[ix],side='left')-1
        ok=loc>=0;ids=ix[ok];pos=loc[ok]
        out[ids]=tab.to_numpy()[pos];src_date[ids]=axis.to_numpy()[pos]
        others=np.stack([donors[t][ids] for t in TICKERS if t!=ticker],axis=1)
        valid=np.isfinite(others).all((1,2))&np.isfinite(out[ids,0])
        votes=((others[:,:,0]==1)&(others[:,:,1]==1)).sum(1)
        out[ids[valid],2]=(votes[valid]>8).astype(float)
    result=q.drop(columns=list(FIELDS)+['feature_source'],errors='ignore').copy()
    for j,c in enumerate(FIELDS):result[c]=out[:,j]
    result['feature_source']=src_date
    return result

def ready(q,k):
    return np.isfinite(q[[f't{k}',f'x{k}']]).all(1).to_numpy()&q.N1.ge(2).to_numpy()&q.N2.ge(2).to_numpy()

def read_raw(end):
    assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03'))
    origin.EARLY_APPROVED=EARLY_APPROVED;origin.FINAL_APPROVED=FINAL_APPROVED
    raw=origin.read_raw(end);source=origin.STATES[id(raw)][1]
    refs=pd.read_csv(ROOT/'g006/parts/a558/sources.csv').query('end==@end').set_index('ticker')
    state={}
    for ticker in TICKERS:
        path=origin.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(ticker+'.parquet')
        bars=origin.audit.read(path,['timestamp','open','close'],end)
        digest=origin.audit.sha(bars);assert len(bars)==refs.loc[ticker,'rows'] and digest==refs.loc[ticker,'sha256']
        if ticker in PAST_BARS:
            old_end,old=PAST_BARS[ticker]
            if end>=old_end:pd.testing.assert_frame_equal(old,bars[bars.timestamp<pd.Timestamp(old_end)+pd.Timedelta(days=1)].reset_index(drop=True),check_exact=True)
        PAST_BARS[ticker]=(end,bars)
        BAR_SOURCES.append(dict(end=end,ticker=ticker,rows=len(bars),sha256=digest))
        own=source.loc[source.ticker.eq(ticker)]
        tab=personal_features(own,bars);state[ticker]=tab
        digest=hashlib.sha256(pd.util.hash_pandas_object(tab.reset_index(names='date'),index=False).to_numpy().tobytes()).hexdigest()
        SOURCES.append(dict(end=end,ticker=ticker,n=len(tab),available=int(tab.x5.notna().sum()),state_sha=digest))
    STATES[id(raw)]=state
    q=append(state,clock.old.control.features(raw,raw[['ticker','date']]))
    for ticker,ix in q.groupby('ticker').indices.items():
        part=q.iloc[ix];bits=np.full((len(part),4),-1,dtype=np.int8)
        for j,c in enumerate(('t5','x5','x22','x63')):
            ok=part.B.gt(0).to_numpy()&np.isfinite(part[c].to_numpy())
            bits[ok,j]=part[c].to_numpy()[ok].astype(np.int8)
        BITS.append(dict(end=end,ticker=ticker,n=len(part),sha256=hashlib.sha256(bits.tobytes(order='C')).hexdigest()))
    return raw



def pairs(raw):return append(STATES[id(raw)],origin.pairs(raw))
def attach(raw,q):return append(STATES[id(raw)],origin.attach(raw,q))

def balanced(z,x):
    z=np.asarray(z,float);x=np.asarray(x,int)
    assert len(z)>0 and z.ndim==x.ndim==1 and len(z)==len(x)
    assert np.isfinite(z).all() and (z>=0).all() and np.isin(x,[0,1]).all()
    n=np.bincount(x,minlength=2);m=float(np.mean(z));v=np.repeat(m,2)
    if n.all():
        w=int(n[0])*int(n[1])/(int(n[0])*int(n[1])+22*len(z))
        v=m+w*(np.array([np.mean(z[x==j]) for j in (0,1)])-m)
    return m,v,n


def hierarchy(r,t,x):
    r=np.asarray(r,float);t=np.asarray(t,int);x=np.asarray(x,int)
    assert r.ndim==t.ndim==x.ndim==1 and len(r)==len(t)==len(x)
    assert np.isfinite(r).all() and (r>=0).all() and np.isin(t,[0,1]).all() and np.isin(x,[0,1]).all()
    m,parent,_=balanced(r,t);n=np.bincount(2*t+x,minlength=4)
    T=np.repeat(parent,2);P=T.copy();V=np.repeat(m,4)
    if m>0:
        for bit in (0,1):
            mask=t==bit;rr=r[mask];xx=x[mask]
            if not len(rr) or not np.any(rr) or len(np.unique(xx))<2:continue
            ratio=rr/float(np.mean(rr));_,W,_=balanced(ratio,xx)
            P[2*bit:2*bit+2]=parent[bit]*W
    else:P=T=V=np.ones(4)
    result={}
    for name,val in [('P',P),('T',T),('V',V)]:
        contrast=.5*((val[1]-val[0])+(val[3]-val[2]))
        beta=np.r_[n,m,val,contrast]
        result[name]=dict(counts=n.copy(),mean=m,values=val.copy(),contrast=contrast,beta=beta)
    return result


def fit(p,cut):
    legacy=origin.earlier.legacy_fit(p,cut)
    z=previous.mature(p,cut).sort_values(['h','ticker','date']);jobs={};counts={}
    for h in H:
        for ticker in sorted(TICKERS):
            own=z[z.h.eq(h)&z.ticker.eq(ticker)];n=len(own);counts[h,ticker]=n
            base=previous.clock.mass.payload(own)
            if base is None:continue
            level=base['c']+base['d'];job=dict(n=n,c=base['c'],d=base['d'],q=base['q'],level=level,co={},eligible={});jobs[h,ticker]=job
            for k in K:
                learn=own[ready(own,k)];eligible=len(learn);job['eligible'][k]=eligible
                if eligible>=22 and base['c']>0:
                    r=learn.rv.to_numpy()/(learn.B.to_numpy()*level)
                    co=hierarchy(r,learn[f't{k}'].to_numpy(int),learn[f'x{k}'].to_numpy(int))
                    for name,v in co.items():job['co'][k,name]=v
            for (k,name),v in job['co'].items():
                rec=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=ticker,k=k,model=name,n=n,available=job['eligible'][k],c=base['c'],d=base['d'],q=base['q'],residual=0.,prior=0.)
                rec.update({f'b{j}':v['beta'][j] if j<len(v['beta']) else np.nan for j in range(17)});COEF.append(rec)
    return legacy,jobs,counts


def predict(q,model,details=False):
    legacy,jobs,counts=model;D0=origin.earlier.controls(q,legacy)[1]
    P=np.repeat(D0[:,None],3,1);T=P.copy();V=P.copy();I0=D0.copy();available=np.zeros_like(P,dtype=bool);arg=np.zeros((len(q),3,3))
    for key,ids in q.groupby(['h','ticker']).indices.items():
        if key not in jobs:continue
        ids=ids[q.B.to_numpy()[ids]>0];job=jobs[key]
        F=q.B.to_numpy()[ids]*job['level'];I0[ids]=F;P[ids]=T[ids]=V[ids]=F[:,None]
        for j,k in enumerate(K):
            good=ready(q.iloc[ids],k);selected=ids[good];targetF=F[good]
            if (k,'P') not in job['co']:continue
            available[selected,j]=True
            cell=2*q[f't{k}'].to_numpy()[selected].astype(int)+q[f'x{k}'].to_numpy()[selected].astype(int)
            for col,(name,dest) in enumerate([('P',P),('V',V),('T',T)]):
                value=targetF*job['co'][k,name]['values'][cell]
                dest[selected,j]=value;arg[selected,j,col]=np.log(value/targetF)
                assert np.isfinite(value).all() and (value>0).all()
    result=(P,D0,I0,T,V,available)
    return result+(arg,) if details else result


def relative_outer(base,P,T,j):
    ratio=np.divide(P,T,out=np.ones_like(P),where=np.isfinite(P)&np.isfinite(T)&(P>0)&(T>0))
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    M=base.M.to_numpy();C=base.C.to_numpy();D=base.D.to_numpy()
    F=C*(M*U*ratio[:,j]+D)
    unchanged=(ratio[:,j]==1);F[unchanged]=base.H152_P22.to_numpy()[unchanged]
    beta=np.zeros_like(ratio);beta[:,j]=C*M*U
    return F,np.log(F/base.H152_P22.to_numpy()),beta,ratio

def m17(q,values):
    result=pd.DataFrame(np.asarray(values)).groupby(q.ticker.to_numpy()).mean()
    assert set(result.index)==set(TICKERS), 'do not silently drop a missing name'
    return result.reindex(sorted(TICKERS)).mean().to_numpy()

def transfer(q,P,D,T):
    r=np.divide(P,T,out=np.ones_like(P),where=(P>0)&(T>0)&np.isfinite(P)&np.isfinite(T))
    A=q[['A5','A22']].to_numpy(float);missing=~np.isfinite(A).all(1)
    A[missing]=D[missing,None];r[missing]=1
    y=q.rv.to_numpy(float);out=[]
    for j,k in enumerate(K):
        ratio=r[:,j];logr=np.log(ratio);a5,a22=A.T
        pred=np.column_stack([a5,a5*ratio,(3*a5+T[:,j])/4,(3*a5+P[:,j])/4,a22,a22*ratio,(3*a22+T[:,j])/4,(3*a22+P[:,j])/4])
        pred[missing]=D[missing,None]
        scores=m17(q,loss(y[:,None],pred))
        c5=y/a5*(1/ratio-1);c22=y/a22*(1/ratio-1)
        high=A.max(1);low=A.min(1);a=np.where(ratio>1,high,low)
        moments=m17(q,np.column_stack([(y/a5-1)*logr,(y/a22-1)*logr,c5,c22,logr,y/a*(1/ratio-1)+logr]))
        out.append(dict(h=int(q.h.iloc[0]),k=k,**dict(zip(('a5','new5','t5','p5','a22','new22','t22','p22'),scores)),**dict(zip(('moment5','moment22','K5','K22','H','worst'),moments))))
    return out,r


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=False);validation=[];parts=[];diagnostics=[];prefix=None;transfers=[];support=[];prefix_checks=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        if prefix is not None:
            for ticker,tab in prefix.items():pd.testing.assert_frame_equal(tab,STATES[id(raw)][ticker].loc[tab.index],check_flags=False)
        else:prefix={ticker:tab.copy() for ticker,tab in STATES[id(raw)].items()}
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]+[(str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31'))]
        for block,start,end in blocks:
            model=fit(p,start)
            for h in H:
                allq=p[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.eq(h)]
                q=allq[allq.rv.gt(0)];P,D,I,T,V,ok,_=predict(q,model,True)
                extra,ratios=transfer(q,P,D,T)
                transfers.extend([dict(branch=branch,block=block,**v) for v in extra])
                if block==str(year):
                    for j,k in enumerate(K):
                        for ticker in TICKERS:
                            values=np.log(ratios[q.ticker.eq(ticker).to_numpy(),j]);support.append(dict(branch=branch,h=h,k=k,ticker=ticker,distinct=len(np.unique(np.round(values,12))),changed_r=int((abs(values)>1e-12).sum())))
                    for ticker in TICKERS:
                        own=q[q.ticker.eq(ticker)]
                        for dt in (own.date.min(),own.date.max()):
                            cutstate={}
                            for name in TICKERS:
                                src=origin.STATES[id(raw)][1];src=src[src.ticker.eq(name)&src.date.lt(dt)]
                                bars=PAST_BARS[name][1];bars=bars[bars.timestamp.lt(dt)].copy()
                                cutstate[name]=personal_features(src,bars)
                            query=pd.DataFrame(dict(ticker=[ticker],date=[dt]))
                            left=append(STATES[id(raw)],query);right=append(cutstate,query)
                            pd.testing.assert_frame_equal(left,right,check_exact=True)
                            prefix_checks.append(dict(branch=branch,h=h,ticker=ticker,date=dt,status='PASS'))
                rates=np.column_stack([q.B,D,I,P,T,V]);scores=pd.DataFrame(loss(q.rv.to_numpy()[:,None],rates)).groupby(q.ticker.to_numpy()).mean().mean()
                for j,k in enumerate(K):validation.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int(allq.rv.eq(0).sum()),base=scores[0],model=scores[3+j],delta=scores[3+j]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[6+j],unbounded=scores[9+j]))
                if block==str(year):
                    for col,name in [(1,'C'),(2,'I'),(3,'P5'),(4,'P22'),(5,'P63')]:parts.append(dict(branch=branch,h=h,rule=name,**decomposition(q,rates[:,col])))
                    AP,AD,AI,AT,AV,Aok,fl=predict(allq,model,True)
                    for ticker in TICKERS:
                        own=allq.ticker.eq(ticker).to_numpy();job=model[1].get((h,ticker))
                        for j,k in enumerate(K):
                            good=own&Aok[:,j];co=None if job is None else job['co'].get((k,'P'))
                            beta=0. if co is None else co['contrast']
                            rec=dict(branch=branch,h=h,ticker=ticker,k=k,n=model[2][h,ticker],eligible=0 if job is None else job['eligible'][k],available=int(good.sum()),beta=beta,sign=0. if abs(beta)<=1e-12 else np.sign(beta))
                            for name,other in [('changed',AI),('changed_v',AV[:,j]),('changed_t',AT[:,j])]:rec[name]=int((good&(abs(np.log(AP[:,j]/other))>1e-12)).sum())
                            for col,name in enumerate('pvt'):
                                rec['outer_'+name]=0;rec['max_'+name]=float(np.max(abs(fl[good,j,col]),initial=0))
                            diagnostics.append(rec)
            print('EARLY588',branch,block,flush=True)
    val=pd.DataFrame(validation);co=pd.DataFrame(COEF).drop_duplicates()
    for name,table in [('transfer',transfers),('support',support),('physical_prefix',prefix_checks),('validation',val),('unbounded',val[['branch','block','h','k','unbounded']].rename(columns={'unbounded':'loss'})),('decomposition',parts),('diagnostics',diagnostics),('coef',co),('sources',SOURCES),('bar_sources',BAR_SOURCES),('bits',BITS)]:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False,mode='x')
    print('PASS independent early588; two-prefix personal features exact; no evaluation reads',flush=True)


import compact588 as storage
import re
ORIGINAL_READ=pd.read_parquet

def install_reader(anchor):
    original_saved=anchor.metrics.saved_frame
    anchor.metrics.saved_frame=lambda n,path: storage.read_registered(path) if n>=588 else original_saved(n,path)
    def read(path,*args,**kwargs):
        name=getattr(path,'name',str(path).split('/')[-1])
        if re.fullmatch(r'H588_P(5|22|63)_(full|T2019|extended)_h(1|5|22)\.parquet',name):
            assert not args and not set(kwargs)-{'columns','filters'}
            columns=kwargs.get('columns');filters=kwargs.get('filters',[])
            if not filters:return storage.read_registered(path,columns=columns)
            assert all(isinstance(v,tuple) and len(v)==3 and v[0] in ('date','tp') and v[1] in ('>=','<=') for v in filters)
            requested=None if columns is None else list(dict.fromkeys([*columns,*[v[0] for v in filters]]))
            frame=storage.read_registered(path,columns=requested)
            for col,op,value in filters:
                value=pd.Timestamp(value);assert pd.Timestamp('2014-01-01')<=value<=pd.Timestamp('2026-02-03')
                frame=frame.loc[frame[col].ge(value) if op=='>=' else frame[col].le(value)]
            return frame if columns is None else frame[columns]
        return ORIGINAL_READ(path,*args,**kwargs)
    pd.read_parquet=read

clock=previous.clock
# Final harness uses only independently implemented older metric and D0 auditors.
from functools import lru_cache
INPUTS=clock.old.INPUTS;CLOCK_SOURCES=clock.old.CLOCK_SOURCES;COMPONENT_SOURCES=clock.old.COMPONENT_SOURCES
COVER=[];FAIL=[];NUMERICAL=[];BASE='H152_P22'
@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end);return raw,pairs(raw)
@lru_cache(None)
def registered_model(period,cut):
    model=fit(final_history(period)[1],cut)
    return model
def levels(raw,p,query,U,period):
    q=attach(raw,clock.old.control.features(raw,query[['ticker','date','h']]))
    P=np.ones((len(q),3));T=P.copy();ready=np.zeros_like(P,dtype=bool);quarters=q.date.dt.to_period('Q')
    initial=pd.Period('2019Q1' if period=='T2019' else '2017Q1');frozen=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01')
    for quarter in quarters.unique():
        idx=np.flatnonzero(quarters.eq(quarter));cut=frozen if quarter==initial else quarter.start_time
        pp,dd,ii,tt,vv,ok=predict(q.iloc[idx],registered_model(period,cut))
        valid=np.isfinite(pp)&(pp>0)&np.isfinite(tt)&(tt>0)
        P[idx]=np.where(valid,pp,1.);T[idx]=np.where(valid,tt,1.);ready[idx]=ok
        for i in idx[valid.all(1)]:COVER.append((period,query.h.iloc[i],query.date.iloc[i],query.ticker.iloc[i],cut))
    return P,T,ready
@lru_cache(None)
def forecasts(period,h,n=588):
    assert FINAL_APPROVED and n==588
    base=anchor.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();P,T,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H588_{rule}';p=base.copy();F,B,beta,ratio=relative_outer(base,P,T,j)
        p[['x1','x2','x3']]=ratio;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F;p['ready588']=ready[:,j]
        np.testing.assert_array_equal(F[ratio[:,j]==1],base[BASE].to_numpy()[ratio[:,j]==1])
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_588.csv').exists()
    global anchor
    anchor=clock.old.load('krug507');rules=('P5','P22','P63')
    install_reader(anchor)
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
                cols=['x1','x2','x3','b1','b2','b3','B',f'H588_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_588_REPEAT.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H588_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready588.to_numpy()
                wait(DATA/f'krug_588/{name}_{period}_h{h}.parquet')
                saved=storage.read_registered(DATA/f'krug_588/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent588',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_588.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_588.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_588.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_588/CHANNELS.csv')
    anchor.metrics.old.RULES[588]=rules
    anchor.metrics.audit(588,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    anchor.core.binding.RULES[588]=rules;anchor.core.binding.retained_baseline(588);anchor.metrics.old.rmse_comparison(588)
    for rule in rules:anchor.metrics.old.benchmark_tables(588,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_588/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_588.csv',index=False)
    pd.DataFrame(origin.SOURCES).to_csv(ROOT/'proverka/A558_SOURCE_588.csv',index=False)
    pd.DataFrame(BAR_SOURCES).to_csv(ROOT/'proverka/BAR_SOURCE_588.csv',index=False)
    pd.DataFrame(BITS).to_csv(ROOT/'proverka/BITS_588.csv',index=False)
    print('PASS independent588 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    assert args.early_approved != args.final_approved
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid'
    assert ROOT.parents[2].name=='PhD_Vol_trading_gl3v_gibrid'
    assert hashlib.sha256((ROOT/'kartochki/K591_krug588.md').read_bytes()).hexdigest()==CARD_SHA
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if EARLY_APPROVED:early()
    else:
        assert (ROOT/'proverka/VERDIKT_EARLY_588.md').exists()
        audit_final()
