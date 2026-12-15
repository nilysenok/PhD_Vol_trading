"""Independent K588, after-exit price revisitation and volume; no author implementation."""
from math import fsum
import argparse,hashlib,subprocess
import numpy as np
import pandas as pd
import krug558 as origin
import krug572 as previous
from krug572 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition
EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_585'
STATES={};BITS=[];COEF=[];SOURCES=[];BAR_SOURCES=[];PAST_BARS={}
FIELDS=('x5','x22','x63','t5','t22','t63','N1','N2')
CARD_SHA=hashlib.sha256(subprocess.check_output(['git','show','2e8511c97:docs/plany/gibrid/kartochki/K588_krug585.md'],cwd=ROOT)).hexdigest()


def quantize(values, scale):
    z=np.rint(np.asarray(values,float)*scale)
    assert np.isfinite(z).all() and (z>=0).all()
    # Python arbitrary-precision integers, including sums and products.
    return [int(v) for v in z]


def shift_bit(values):
    assert len(values)==22
    a=sum(int(v) for v in values[-5:]);d=sum(int(v) for v in values[:-5])
    return int(17*a>5*d)


def events(close, volume):
    close=np.asarray(close,float);volume=np.asarray(volume,float)
    assert close.shape==volume.shape==(51,)
    assert not np.isinf(close).any()
    known=np.isfinite(close);assert (close[known]>0).all()
    assert np.isfinite(volume[known]).all() and (volume[known]>=0).all()
    points=set();prices=set();flags=[];weights=[];values=[]
    for i,c in enumerate(close):
        if not np.isfinite(c):continue
        prices.add(float(c))
        if i and np.isfinite(close[i-1]) and close[i-1]!=c:
            flags.append(int(float(c) in points));weights.append(float(volume[i]));values.append(float(c))
        points.add(float(c))
    return dict(n=len(flags),r=sum(flags),flags=flags,weights=weights,values=values,prices=prices)


def return_bits(old,new):
    if old['n']<2 or new['n']<2 or fsum(new['weights'])<=0:return None
    n=new['n'];r=new['r']
    v=fsum(new['weights']);nr=fsum(v for v,f in zip(new['weights'],new['flags']) if f)
    return [int(r*old['n']<old['r']*n),int(nr/v<r/n-1.e-12),int(2*sum(c in old['prices'] for c in new['values'])<n)]


def personal_features(source, rows):
    source=source.sort_values('date');dates=pd.DatetimeIndex(source.date)
    assert dates.is_unique and dates.is_monotonic_increasing
    stamp=pd.DatetimeIndex(rows.timestamp);assert stamp.is_unique and stamp.is_monotonic_increasing
    day=stamp.normalize();minute=(stamp-day).total_seconds().to_numpy()/60
    mask=np.isin(minute,np.arange(600,1101,10));grid={}
    for field in ('close','volume'):
        table=pd.DataFrame(dict(date=day[mask],minute=minute[mask].astype(int),value=rows[field].to_numpy(float)[mask])).pivot(index='date',columns='minute',values='value')
        grid[field]=table.reindex(index=dates,columns=np.arange(600,1101,10)).to_numpy()
    stats=[events(c,v) for c,v in zip(grid['close'],grid['volume'])]
    valid=np.isfinite(source.rv.to_numpy(float))&(source.rv.to_numpy(float)>=0)
    rv=np.zeros(len(dates),object);rv[valid]=quantize(source.rv.to_numpy(float)[valid],1.e12)
    valid &= ~((source.ticker.to_numpy()=='IRAO')&(dates==BAD))
    out=np.full((len(dates),len(FIELDS)),np.nan)
    for i in range(21,len(dates)):
        if not valid[i-21:i+1].all():continue
        x=return_bits(stats[i-1],stats[i])
        if x is None:continue
        t=shift_bit(rv[i-21:i+1]);out[i]=[*x,t,t,t,22,22]
    return pd.DataFrame(out,index=dates,columns=FIELDS)


def append(state,q):
    out=np.full((len(q),len(FIELDS)),np.nan);src_date=np.full(len(q),np.datetime64('NaT'),dtype='datetime64[ns]')
    for ticker,ix in q.groupby('ticker').indices.items():
        tab=state[ticker];axis=pd.DatetimeIndex(tab.index);loc=axis.searchsorted(q.date.iloc[ix],side='left')-1
        valid=loc>=0;rows=ix[valid];src=loc[valid]
        assert (axis[src]<q.date.iloc[rows]).all()
        out[rows]=tab.to_numpy()[src];src_date[rows]=axis.to_numpy()[src]
    result=q.drop(columns=list(FIELDS)+['feature_source'],errors='ignore').copy()
    for i,c in enumerate(FIELDS):result[c]=out[:,i]
    result['feature_source']=src_date
    return result



def read_raw(end):
    assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03'))
    origin.EARLY_APPROVED=EARLY_APPROVED;origin.FINAL_APPROVED=FINAL_APPROVED
    raw=origin.read_raw(end);source=origin.STATES[id(raw)][1]
    refs=pd.read_csv(ROOT/'g006/parts/a558/sources.csv').query('end==@end').set_index('ticker')
    state={}
    for ticker in TICKERS:
        path=origin.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(ticker+'.parquet')
        fields=['timestamp','open','high','low','close','volume']
        bars=origin.audit.read(path,fields,end)
        prices=bars[['open','high','low','close']].to_numpy(float)
        assert np.isfinite(prices).all() and (prices>0).all() and np.isfinite(bars.volume).all() and bars.volume.ge(0).all()
        assert (bars.low<=bars[['open','close']].min(axis=1)).all() and (bars.high>=bars[['open','close']].max(axis=1)).all()
        narrow=bars[['timestamp','open','close']]
        a558=origin.audit.read(path,['timestamp','open','close'],end)
        pd.testing.assert_frame_equal(narrow,a558,check_exact=True)
        assert len(bars)==refs.loc[ticker,'rows'] and origin.audit.sha(narrow)==refs.loc[ticker,'sha256']
        norm=bars.astype({f:'float64' for f in fields[1:]}).copy();norm.timestamp=norm.timestamp.astype('datetime64[ns]');norm.insert(0,'ticker',ticker);norm=norm.sort_values('timestamp').reset_index(drop=True)
        digest=origin.audit.sha(norm)
        old=pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker']).loc[(end,ticker)]
        assert len(norm)==old.rows and digest==old.sha256
        inventory=pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv').set_index(['source_id','block','ticker'])
        for block,(lo,hi) in dict(A=(2014,2016),B=(2016,2017),C=(2014,2018),D=(2018,2019)).items():
            if hi>int(end[:4])+1:continue
            part=norm[norm.timestamp.dt.year.ge(lo)&norm.timestamp.dt.year.lt(hi)]
            ref=inventory.loc[('S02',block,ticker)];assert len(part)==ref.rows and origin.audit.sha(part)==ref.sha256_normalized
        if ticker in PAST_BARS:
            old_end,previous_bars=PAST_BARS[ticker]
            if end>=old_end:pd.testing.assert_frame_equal(previous_bars,bars[bars.timestamp<pd.Timestamp(old_end)+pd.Timedelta(days=1)].reset_index(drop=True),check_exact=True)
        PAST_BARS[ticker]=(end,bars)
        BAR_SOURCES.append(dict(end=end,ticker=ticker,rows=len(bars),sha256=digest,a558_sha=origin.audit.sha(narrow)))
        own=source.loc[source.ticker.eq(ticker)]
        tab=personal_features(own,bars);state[ticker]=tab
        digest=hashlib.sha256(pd.util.hash_pandas_object(tab.reset_index(names='date'),index=False).to_numpy().tobytes()).hexdigest()
        SOURCES.append(dict(end=end,ticker=ticker,n=len(tab),available=int(tab.x5.notna().sum()),state_sha=digest))
    STATES[id(raw)]=state
    q=append(state,clock.old.control.features(raw,raw[['ticker','date']]))
    for ticker,ix in q.groupby('ticker').indices.items():
        part=q.iloc[ix];bits=np.full((len(part),4),-1,dtype=np.int8)
        ready=part.B.gt(0).to_numpy()&np.isfinite(part[['t5','x5','x22','x63']]).all(axis=1).to_numpy()
        bits[ready]=part[['t5','x5','x22','x63']].to_numpy()[ready].astype(np.int8)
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
            level=base['c']+base['d'];ready=np.isfinite(own[list(FIELDS[:6])]).all(1)&own.N1.ge(2)&own.N2.ge(2)
            learn=own[ready];eligible=len(learn)
            job=dict(n=n,c=base['c'],d=base['d'],q=base['q'],level=level,co={},eligible=eligible);jobs[h,ticker]=job
            if eligible>=22 and base['c']>0:
                r=learn.rv.to_numpy()/(learn.B.to_numpy()*level)
                for k in K:
                    co=hierarchy(r,learn[f't{k}'].to_numpy(int),learn[f'x{k}'].to_numpy(int))
                    for name,v in co.items():job['co'][k,name]=v
            for (k,name),v in job['co'].items():
                rec=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=ticker,k=k,model=name,n=n,available=eligible,c=base['c'],d=base['d'],q=base['q'],residual=0.,prior=0.)
                rec.update({f'b{j}':v['beta'][j] if j<len(v['beta']) else np.nan for j in range(17)});COEF.append(rec)
    return legacy,jobs,counts


def predict(q,model,details=False):
    legacy,jobs,counts=model;D0=origin.earlier.controls(q,legacy)[1]
    P=np.repeat(D0[:,None],3,1);T=P.copy();V=P.copy();I0=D0.copy();ready=np.zeros_like(P,dtype=bool);arg=np.zeros((len(q),3,3))
    for key,ids in q.groupby(['h','ticker']).indices.items():
        if key not in jobs:continue
        ids=ids[q.B.to_numpy()[ids]>0];job=jobs[key]
        F=q.B.to_numpy()[ids]*job['level'];I0[ids]=F;P[ids]=T[ids]=V[ids]=F[:,None]
        good=np.isfinite(q[list(FIELDS[:6])].to_numpy(dtype=float)[ids]).all(1)&q.N1.to_numpy()[ids].__ge__(2)&q.N2.to_numpy()[ids].__ge__(2)
        selected=ids[good];targetF=F[good]
        for j,k in enumerate(K):
            if (k,'P') not in job['co']:continue
            ready[selected,j]=True
            cell=2*q[f't{k}'].to_numpy()[selected].astype(int)+q[f'x{k}'].to_numpy()[selected].astype(int)
            for col,(name,dest) in enumerate([('P',P),('V',V),('T',T)]):
                value=targetF*job['co'][k,name]['values'][cell]
                dest[selected,j]=value;arg[selected,j,col]=np.log(value/targetF)
                assert np.isfinite(value).all() and (value>0).all()
    result=(P,D0,I0,T,V,ready)
    return result+(arg,) if details else result


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=False);validation=[];parts=[];diagnostics=[];prefix=None
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        if prefix is not None:
            for ticker,tab in prefix.items():pd.testing.assert_frame_equal(tab,STATES[id(raw)][ticker].loc[tab.index])
        else:prefix={ticker:tab.copy() for ticker,tab in STATES[id(raw)].items()}
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]+[(str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31'))]
        for block,start,end in blocks:
            model=fit(p,start)
            for h in H:
                allq=p[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.eq(h)]
                q=allq[allq.rv.gt(0)];P,D,I,T,V,ok,_=predict(q,model,True)
                rates=np.column_stack([q.B,D,I,P,T,V]);scores=pd.DataFrame(loss(q.rv.to_numpy()[:,None],rates)).groupby(q.ticker.to_numpy()).mean().mean()
                for j,k in enumerate(K):validation.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int(allq.rv.eq(0).sum()),base=scores[0],model=scores[3+j],delta=scores[3+j]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[6+j],unbounded=scores[9+j]))
                if block==str(year):
                    for col,name in [(1,'C'),(2,'I'),(3,'P5'),(4,'P22'),(5,'P63')]:parts.append(dict(branch=branch,h=h,rule=name,**decomposition(q,rates[:,col])))
                    AP,AD,AI,AT,AV,Aok,fl=predict(allq,model,True)
                    for ticker in TICKERS:
                        own=allq.ticker.eq(ticker).to_numpy();job=model[1].get((h,ticker))
                        for j,k in enumerate(K):
                            good=own&Aok[:,j];co=None if job is None else job['co'].get((k,'P'))
                            beta=np.nan if co is None else co['contrast']
                            rec=dict(branch=branch,h=h,ticker=ticker,k=k,n=model[2][h,ticker],eligible=0 if job is None else job['eligible'],available=int(good.sum()),beta=beta,sign=0. if abs(beta)<=1e-12 else np.sign(beta))
                            for name,other in [('changed',AI),('changed_v',AV[:,j]),('changed_t',AT[:,j])]:rec[name]=int((good&(abs(np.log(AP[:,j]/other))>1e-12)).sum())
                            for col,name in enumerate('pvt'):
                                rec['outer_'+name]=0;rec['max_'+name]=float(np.max(abs(fl[good,j,col]),initial=0))
                            diagnostics.append(rec)
            print('EARLY585',branch,block,flush=True)
    val=pd.DataFrame(validation);co=pd.DataFrame(COEF).drop_duplicates()
    for name,table in [('validation',val),('unbounded',val[['branch','block','h','k','unbounded']].rename(columns={'unbounded':'loss'})),('decomposition',parts),('diagnostics',diagnostics),('coef',co),('sources',SOURCES),('bar_sources',BAR_SOURCES),('bits',BITS)]:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False,mode='x')
    print('PASS independent early585; two-prefix personal features exact; no evaluation reads',flush=True)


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
def forecasts(period,h,n=585):
    assert FINAL_APPROVED and n==585
    base=anchor.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H585_{rule}';p=base.copy();F,B,beta=clock.old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        p['ready585']=ready[:,j]
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_585.csv').exists()
    global anchor
    anchor=clock.old.load('krug507');rules=('P5','P22','P63')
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
                cols=['x1','x2','x3','b1','b2','b3','B',f'H585_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_585.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H585_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready585.to_numpy()
                wait(DATA/f'krug_585/{name}_{period}_h{h}.parquet')
                saved=clock.old.compact519.read(DATA/f'krug_585/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent585',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_585.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_585.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_585.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_585/CHANNELS.csv')
    anchor.metrics.old.RULES[585]=rules
    anchor.metrics.audit(585,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    anchor.core.binding.RULES[585]=rules;anchor.core.binding.retained_baseline(585);anchor.metrics.old.rmse_comparison(585)
    for rule in rules:anchor.metrics.old.benchmark_tables(585,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_585/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_585.csv',index=False)
    pd.DataFrame(origin.SOURCES).to_csv(ROOT/'proverka/A558_SOURCE_585.csv',index=False)
    pd.DataFrame(BAR_SOURCES).to_csv(ROOT/'proverka/BAR_SOURCE_585.csv',index=False)
    pd.DataFrame(BITS).to_csv(ROOT/'proverka/BITS_585.csv',index=False)
    print('PASS independent585 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    assert args.early_approved != args.final_approved
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid'
    assert ROOT.parents[2].name=='PhD_Vol_trading_gl3v_gibrid'
    assert hashlib.sha256((ROOT/'kartochki/K588_krug585.md').read_bytes()).hexdigest()==CARD_SHA
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if EARLY_APPROVED:early()
    else:
        assert (ROOT/'proverka/VERDIKT_EARLY_585.md').exists()
        audit_final()
