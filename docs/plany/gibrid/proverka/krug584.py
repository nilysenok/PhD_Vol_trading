"""Independent K587, mature personal level vs timing; no author implementation."""
from math import fsum
import argparse,hashlib,subprocess
import numpy as np
import pandas as pd
import krug558 as origin
import krug572 as previous
from krug572 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition
EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_584'
STATES={};SOURCES=[];BAR_SOURCES=[];PAST_BARS={}
FIELDS=('x5','x22','x63','t5','t22','t63','N1','N2')
CARD_SHA=hashlib.sha256(subprocess.check_output(['git','show','193288e32:docs/plany/gibrid/kartochki/K587_krug584.md'],cwd=ROOT)).hexdigest()
from krug579 import fit,predict,COEF  # same collector as fit
from math import log
def gap(ys,jumps,h):
    """Newest (u) first, then its actual predecessors, including invalid observations."""
    if len(ys)<27+h or len(jumps)<27+h:return None
    y=ys[:27+h];z=jumps[:27+h]
    if not(np.isfinite(y).all() and np.isfinite(z).all() and (y>0).all() and (z>=0).all() and (z<=y).all()):return None
    tick=[int(a) for a in np.rint(y[:22]*1e12)]
    t=int(17*sum(tick[:5])>5*sum(tick[5:]))
    d=[];ell=[]
    for j in range(5):
        start=j+h+1
        a=fsum(y[start:start+5])/5;long=fsum(y[start:start+22])/22
        d.append(1/long-1/a);ell.append(log(long/a))
    dbar=fsum(d)/5
    def cov(q):
        m=fsum(q)/5
        return fsum((x-dbar)*(v-m) for x,v in zip(d,q))/5
    parts=(fsum(ell)/5+dbar*(fsum(y[:5])/5),cov(y[:5]-z[:5]),cov(z[:5]))
    direct=fsum(c*v+g for c,v,g in zip(d,y[:5],ell))/5
    scale=1+fsum(abs(c*v)+abs(g) for c,v,g in zip(d,y[:5],ell))/5
    residual=abs(fsum(parts)-direct)/scale
    assert residual<=1e-11
    return t,tuple(int((2*t-1)*p>1e-12) for p in parts),parts,residual

def sequence(source,h):
    seq=pd.DatetimeIndex(source.date)
    assert seq.is_monotonic_increasing and seq.is_unique
    y=source.rv.to_numpy(float).copy()
    z=source.jump.to_numpy(float)
    if len(y) and source.ticker.iloc[0]=='IRAO':y[seq==BAD]=np.nan
    out=np.full((len(source),len(FIELDS)),np.nan);maximum=0.
    # Each row holds the state at u, usable after u.
    for i in range(26+h,len(y)):
        res=gap(y[i::-1],z[i::-1],h)
        if res is None:continue
        t,x,parts,err=res;maximum=max(maximum,err)
        out[i,:]=[*x,t,t,t,5,5]
    return pd.DataFrame(out,index=seq,columns=FIELDS),maximum

def append(state,q):
    data=np.full((len(q),len(FIELDS)),np.nan);stamp=np.full(len(q),np.datetime64('NaT'),dtype='datetime64[ns]')
    for key,ids in q.groupby(['ticker','h']).indices.items():
        if key[1]==0:continue  # D0 calibration rows have no K587 forecast
        tab=state[key];where=tab.index.searchsorted(q.date.iloc[ids],side='left')-1
        take=where>=0;loc=ids[take];pos=where[take]
        data[loc]=tab.to_numpy()[pos];stamp[loc]=tab.index.to_numpy()[pos]
        assert (stamp[loc]<q.date.to_numpy()[loc]).all()
    result=q.copy()
    for col,a in zip(FIELDS,data.T):result[col]=a
    return result.assign(feature_source=stamp)

def read_raw(end):
    assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03'))
    origin.EARLY_APPROVED=EARLY_APPROVED;origin.FINAL_APPROVED=FINAL_APPROVED
    raw=origin.read_raw(end);source=origin.STATES[id(raw)][1];state={}
    refs=pd.read_csv(ROOT/'g006/parts/a558/sources.csv').query('end==@end').set_index('ticker')
    for ticker in TICKERS:
        file=origin.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(ticker+'.parquet')
        bars=origin.audit.read(file,['timestamp','open','close'],end)
        digest=origin.audit.sha(bars)
        assert len(bars)==refs.loc[ticker,'rows'] and digest==refs.loc[ticker,'sha256']
        BAR_SOURCES.append(dict(end=end,ticker=ticker,rows=len(bars),sha256=digest))
        tape=source.loc[source.ticker.eq(ticker)]
        for h in H:
            seq,err=sequence(tape,h);state[ticker,h]=seq
            bits=seq[['t5','x5','x22','x63']].shift().fillna(-1).to_numpy(np.int8)
            SOURCES.append(dict(end=end,ticker=ticker,h=h,n=len(tape),available=(bits[:,0]>=0).sum(),sha256=hashlib.sha256(bits.tobytes()).hexdigest(),identity_scaled=err))
    STATES[id(raw)]=state
    return raw

def pairs(raw):return append(STATES[id(raw)],origin.pairs(raw))
def attach(raw,q):return append(STATES[id(raw)],origin.attach(raw,q))

def physical(raw,q,h):
    # Independent reference per contractual request, historical forecasts on strict prefixes.
    source=origin.STATES[id(raw)][1]
    for ticker,g in q.groupby('ticker'):
        tape=source[source.ticker.eq(ticker)].reset_index(drop=True)
        for s in (g.date.min(),g.date.max()):
            past=tape[tape.date<s].copy()
            assert past.date.max()<s
            row=g[g.date.eq(s)].iloc[0]
            assert row.feature_source==past.date.iloc[-1]
            clean=past.tail(27+h)
            expected=sequence(clean,h)[0].iloc[-1].to_numpy()
            np.testing.assert_array_equal(expected,row[list(FIELDS)].to_numpy(float))
            if not np.isfinite(expected).all():continue
            outcomes=[]
            for j in range(1,6):
                target=past.iloc[-j];issuance=past.iloc[-j-h].date
                assert issuance<target.date<s
                hist=past.loc[past.date<issuance,'rv']
                assert len(hist)==len(past)-j-h
                a=fsum(hist.tail(5))/5;d=fsum(hist.tail(22))/22
                outcomes.append((target.rv,target.jump,1/d-1/a,log(d/a)))
            y,z,d,l=np.array(outcomes).T
            cov=lambda v:fsum((d[i]-d[j])*(v[i]-v[j]) for i in range(5) for j in range(i))/25
            components=[fsum(l)/5+fsum(y)*fsum(d)/25,cov(y-z),cov(z)]
            bits=[int((2*row.t5-1)*x>1e-12) for x in components]
            np.testing.assert_array_equal(expected[:3],bits)
    assert q.ticker.nunique()==17
    print('strict raw prefixes',h,len(q),q.date.min(),q.date.max(),flush=True)

def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True);assert not any(OUT.iterdir());validation=[];parts=[];diagnostics=[];prefix=None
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
                if block==str(year):physical(raw,allq,h)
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
            print('EARLY584',branch,block,flush=True)
    val=pd.DataFrame(validation);co=pd.DataFrame(COEF).drop_duplicates()
    for name,table in [('validation',val),('unbounded',val[['branch','block','h','k','unbounded']].rename(columns={'unbounded':'loss'})),('decomposition',parts),('diagnostics',diagnostics),('coef',co),('sources',SOURCES),('bar_sources',BAR_SOURCES)]:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False,mode='x')
    print('PASS independent early584; two-prefix features exact; no evaluation reads',flush=True)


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
def forecasts(period,h,n=584):
    assert FINAL_APPROVED and n==584
    base=anchor.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H584_{rule}';p=base.copy();F,B,beta=clock.old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        p['ready584']=ready[:,j]
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_584.csv').exists()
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
                cols=['x1','x2','x3','b1','b2','b3','B',f'H584_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_584.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H584_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready584.to_numpy()
                wait(DATA/f'krug_584/{name}_{period}_h{h}.parquet')
                saved=clock.old.compact519.read(DATA/f'krug_584/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent584',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_584.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_584.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_584.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_584/CHANNELS.csv')
    anchor.metrics.old.RULES[584]=rules
    anchor.metrics.audit(584,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    anchor.core.binding.RULES[584]=rules;anchor.core.binding.retained_baseline(584);anchor.metrics.old.rmse_comparison(584)
    for rule in rules:anchor.metrics.old.benchmark_tables(584,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_584/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_584.csv',index=False)
    pd.DataFrame(origin.SOURCES).to_csv(ROOT/'proverka/A558_SOURCE_584.csv',index=False)
    pd.DataFrame(BAR_SOURCES).to_csv(ROOT/'proverka/BAR_SOURCE_584.csv',index=False)
    print('PASS independent584 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    assert args.early_approved != args.final_approved
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid'
    assert ROOT.parents[2].name=='PhD_Vol_trading_gl3v_gibrid'
    assert hashlib.sha256((ROOT/'kartochki/K587_krug584.md').read_bytes()).hexdigest()==CARD_SHA
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if EARLY_APPROVED:early()
    else:
        assert (ROOT/'proverka/VERDIKT_EARLY_584.md').exists()
        audit_final()
