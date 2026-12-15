"""Independent K564: only own prior audits are imported; final gate is closed."""
import argparse
from math import fsum
import numpy as np
import pandas as pd
import krug560 as old
from krug560 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition
EARLY_APPROVED=False
FINAL_APPROVED=False
NORMAL_ORDER=False
OUT=ROOT/'proverka/early_561'
W=old.W+('first','concentration','regular')
WK={5:W+('quadruples','D1','reversal_A','U','V','UV','UF','VF'),22:W+('sg','sa','ae','retention','gap_energy'),63:W+('donors','sign','S','absS','E','L','position')}
COLS=tuple(dict.fromkeys([c for k in K for c in WK[k]]+['x5','x22','x63']))
STATES={};COEF=[];SOURCES=[]

def elementary(bars):
    """Returns shared-close quadruples and retention; preserves actual time gaps."""
    stamp=pd.DatetimeIndex(bars.timestamp);close=bars.close.to_numpy()
    assert stamp.is_monotonic_increasing and stamp.is_unique and (close>0).all()
    r=np.r_[0.,np.log(close[1:]/close[:-1])]
    days=stamp.normalize();same=np.r_[False,days[1:]==days[:-1]]
    regular=same & np.r_[False,(stamp[1:]-stamp[:-1])==pd.Timedelta(minutes=10)]
    groups={};intervals={}
    for day,ix in pd.Series(np.arange(len(stamp)),index=days).groupby(level=0,sort=False):
        ids=ix.to_numpy();rr=r[ids];energy=fsum(rr*rr);n=len(ids)
        reg=regular[ids];valid=np.flatnonzero(reg)
        rec=dict(y=energy,first=rr[0]**2/energy if energy else 0.,concentration=fsum((rr*rr)**2)/energy**2 if energy else 0.,regular=int(reg.sum())/n)
        for c in COLS:
            if c not in rec:rec[c]=np.nan
        triples=[rr[j-2:j+1] for j in range(3,n) if reg[j-2:j+1].all()]
        if triples:
            z=np.asarray(triples);den=fsum((z*z).sum(1)/3)
            if den>0:
                x,y,z=z.T;d=fsum((abs(x*y)+abs(y*z))/2-abs(x*z))/den;a=-fsum(x*y+y*z)/(2*den)
                u,v=max(d,0.),max(a,0.)
                rec.update(quadruples=len(triples),D1=d,reversal_A=a,U=u,V=v,UV=u*v)
        if ids[0]>0 and n>=4 and reg[1:4].all():
            g=rr[0];a=fsum(rr[1:4]);den=g*g+a*a
            if den>0:rec.update(sg=np.sign(g),sa=np.sign(a),ae=a*a/energy,retention=2*g*a/den,gap_energy=g*g/den,x22=2*g*a/den*g*g/energy)
        own={}
        for j in valid:
            end=stamp[ids[j]];own[end]=(float(rr[j]),int(j))
        intervals[day]=own
        if len(valid) and np.max(abs(rr[valid]))>0:
            j=valid[np.argmax(abs(rr[valid]))]
            rec.update(peak_time=stamp[ids[j]],peak_r=rr[j],position=(np.flatnonzero(valid==j)[0]+1)/len(valid))
        groups[day]=rec
    return pd.DataFrame.from_dict(groups,orient='index'),intervals

def features(allbars):
    daily={};intervals={}
    for t,b in allbars.items():daily[t],intervals[t]=elementary(b)
    for t,p in daily.items():
        for date,r in p.iterrows():
            if not np.isfinite(r.get('peak_r',np.nan)):continue
            donors=[]
            for other in TICKERS:
                if other==t or (other=='IRAO' and date==BAD):continue
                value=intervals[other].get(date,{}).get(r.peak_time)
                if value is not None:donors.append(np.sign(value[0]))
            if len(donors)>=2:
                s=fsum(donors)/len(donors);e=r.peak_r**2/r.y;l=np.sign(r.peak_r)*s
                p.loc[date,['donors','sign','S','absS','E','L','x63']]=[len(donors)/16,np.sign(r.peak_r),s,abs(s),e,l,e*l]
    return daily

def merge_profile(p,daily):
    v=p.reindex(columns=COLS).copy();d=daily.reindex(v.index)
    for c in d.columns.intersection(COLS):
        if c not in old.W:v[c]=d[c]
    F=v['share'].to_numpy();v['UF']=v.U*F;v['VF']=v.V*F;v['x5']=v.U*v.V*F
    valid=p.event.notna() & p.freq.notna();v.loc[~valid,:]=np.nan
    return v

def read_raw(end):
    assert EARLY_APPROVED and end in ('2016-12-31','2018-12-31') or FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03')
    old.EARLY_APPROVED=EARLY_APPROVED;old.FINAL_APPROVED=FINAL_APPROVED
    raw=old.read_raw(end);_,source=old.prev.last.STATES[id(raw)]
    refs=pd.read_csv(ROOT/'g006/parts/a558/sources.csv').query('end==@end').set_index('ticker');bars={}
    for t in TICKERS:
        path=old.prev.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(t+'.parquet')
        b=old.prev.audit.read(path,['timestamp','open','close'],end);sha=old.prev.audit.sha(b)
        assert len(b)==refs.loc[t,'rows'] and sha==refs.loc[t,'sha256']
        SOURCES.append(dict(end=end,ticker=t,rows=len(b),sha256=sha));bars[t]=b
    day=features(bars);profiles={}
    for t,p in old.STATES[id(raw)].items():
        profiles[t]=merge_profile(p,day[t])
    STATES[id(raw)]=profiles
    return raw

def append(raw,q):
    out=np.full((len(q),len(COLS)),np.nan)
    for t,ix in q.groupby('ticker').indices.items():
        p=STATES[id(raw)][t];dates=pd.DatetimeIndex(q.date.iloc[ix]);pos=p.index.searchsorted(dates,side='left')-1
        good=(pos>=21)&q.B.iloc[ix].gt(0).to_numpy();ids=ix[good];part=p.iloc[pos[good]].copy()
        assert (part.index<dates[good]).all()
        part.logB=np.log(q.B.to_numpy()[ids]);part.logY=np.log(part.logY.to_numpy()/q.B.to_numpy()[ids]);out[ids]=part.to_numpy()
    return pd.concat([q,pd.DataFrame(out,columns=COLS,index=q.index)],axis=1)

def pairs(raw):
    _,s=old.prev.last.STATES[id(raw)];p=old.prev.earlier.old.pairs(raw)
    return append(raw,p.merge(s[['ticker','date','jump']].rename(columns={'date':'tp','jump':'target_jump'}),on=['ticker','tp'],how='left',validate='many_to_one'))

def regression(x,y):
    if not NORMAL_ORDER:return old.regression(x,y)
    Z,param=old.prev.design(x)
    matrix=np.einsum('ij,ik->jk',Z,Z)+22*np.eye(Z.shape[1])
    rhs=np.einsum('ij,i->j',Z,y)
    beta=np.linalg.solve(matrix,rhs);beta[~param[0]]=0.
    residual=np.max(abs(np.einsum('ij,j->i',matrix,beta)-rhs))
    assert residual<=1e-9*max(1.,np.max(abs(rhs)))
    return param,beta,residual

def fit(p,cut):
    base=old.prev.earlier.legacy_fit(p,cut)
    mask=p.date.ge(START)&p.tp.lt(cut)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p[mask].sort_values(['h','ticker','date']);jobs={};counts={}
    for h in H:
        for t in TICKERS:
            v=z[z.h.eq(h)&z.ticker.eq(t)];counts[h,t]=len(v);job=old.payload(v)
            if job is None:continue
            co={};job['co']=co;job['available']={};jobs[h,t]=job
            for k in K:
                columns=list(WK[k])+[f'x{k}'];valid=np.isfinite(v[columns]).all(1);vv=v[valid];job['available'][k]=len(vv)
                if len(vv)<22 or job['c']<=0:continue
                D=(vv.target_jump/vv.B).to_numpy();R=(vv.rv/vv.B).to_numpy();ell=job['c']+job['d']
                for name,xx,response in [('P',columns,R-ell),('V',list(WK[k]),R-ell),('T',columns,D-job['d'])]:
                    param,beta,err=regression(vv[xx].to_numpy(),response)
                    co[k,name]=(param,beta,err)
                    rec=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=t,k=k,model=name,n=job['n'],available=len(vv),c=job['c'],d=job['d'],q=job['q'],residual=err)
                    rec.update({f'b{j}':a for j,a in enumerate(beta)});COEF.append(rec)
    return base,jobs,counts

def predict(q,model,details=False):
    legacy,jobs,counts=model;D0=old.prev.earlier.controls(q,legacy)[1]
    P=np.repeat(D0[:,None],3,1);T=P.copy();V=P.copy();I0=D0.copy();ok=np.zeros_like(P,dtype=bool);floors=np.zeros((len(q),3,3),bool)
    for key,ids in q.groupby(['h','ticker']).indices.items():
        if key not in jobs:continue
        ids=ids[q.B.to_numpy()[ids]>0];job=jobs[key];c,d=job['c'],job['d'];ell=c+d;B=q.B.to_numpy()[ids]
        I0[ids]=B*ell;P[ids]=T[ids]=V[ids]=I0[ids,None]
        for j,k in enumerate(K):
            columns=list(WK[k])+[f'x{k}'];good=np.isfinite(q[columns].to_numpy()[ids]).all(1)
            if (k,'P') not in job['co']:continue
            ii=ids[good];bb=B[good];ok[ii,j]=True
            for col,(name,xx,dest) in enumerate([('P',columns,P),('V',list(WK[k]),V),('T',columns,T)]):
                param,beta,_=job['co'][k,name];Z=old.prev.design(q[xx].to_numpy()[ii],param)[0];correction=np.einsum('ij,j->i',Z,beta)
                level=d if name=='T' else ell;floors[ii,j,col]=level+correction<.01*level
                dest[ii,j]=bb*((c if name=='T' else 0)+np.maximum(.01*level,level+correction))
    result=(P,D0,I0,T,V,ok)
    return result+(floors,) if details else result

def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True);rows=[];parts=[];diagnostics=[]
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
                            rec=dict(branch=branch,h=h,ticker=t,k=k,n=model[2][h,t],available=0 if job is None else job['available'][k],active=int(active.sum()),changed=int((active&(abs(np.log(AX[:,j]/AV[:,j]))>1e-12)).sum()),changed_i=int((active&(abs(np.log(AX[:,j]/AI))>1e-12)).sum()),beta=coeff)
                            for col,name in enumerate(['P','V','T']):rec['floor_'+name]=int((own&fl[:,j,col]).sum())
                            for sign,name in [(-1,'down'),(1,'up')]:
                                mask=own&allq.rv.gt(0).to_numpy()&((AX[:,j]<AV[:,j]) if sign<0 else (AX[:,j]>AV[:,j]))
                                rec[name]=fsum(loss(allq.rv.to_numpy()[mask],AX[mask,j])-loss(allq.rv.to_numpy()[mask],AV[mask,j]))
                            diagnostics.append(rec)
            print('EARLY561',branch,block,flush=True)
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
    raw=read_raw(end);history=pairs(raw);history.to_pickle(ROOT/f'proverka/HISTORY_561_{period}.pkl');return raw,history
@lru_cache(None)
def registered_model(period,cut):return fit(final_history(period)[1],cut)
def attach(raw,q):return append(raw,old.prev.earlier.old.attach(raw,q))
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
def forecasts(period,h,n=561):
    assert FINAL_APPROVED and n==561
    base=previous.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H561_{rule}';p=base.copy();F,B,beta=old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=old.compact519.read(DATA/f'krug_561/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):
            delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
            for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_561.csv').exists()
    global previous
    previous=old.load('krug507');rules=('P5','P22','P63')
    for period in ('full','T2019','extended'):
        for h in H:forecasts(period,h);print('independent561',period,h,len(FAIL),'excesses',flush=True)
    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_561.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_561.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_561.csv',index=False);raise ValueError('independent pass exceeds threshold')
    previous.metrics.old.RULES[561]=rules
    previous.metrics.audit(561,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[561]=rules;previous.core.binding.retained_baseline(561);previous.metrics.old.rmse_comparison(561)
    for rule in rules:previous.metrics.old.benchmark_tables(561,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_561/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_561.csv',index=False)
    print('PASS independent561 all forecasts/statistics/CHANNELS',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');parser.add_argument('--normal-order',action='store_true');args=parser.parse_args();NORMAL_ORDER=args.normal_order
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved;assert EARLY_APPROVED != FINAL_APPROVED
    if EARLY_APPROVED:early()
    else:audit_final()
