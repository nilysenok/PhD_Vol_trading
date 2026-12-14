"""K553 discrete allocation, rank control, and transfer audit."""
import argparse
from functools import lru_cache
import numpy as np
import pandas as pd
import krug548 as earlier
from krug548 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,CLOCK_SOURCES,COMPONENT_SOURCES,decomposition,standard,standardize
OUT=ROOT/'proverka/early_550'
EARLY_APPROVED=False
FINAL_APPROVED=False
PROFILES={}
FEATURES=['X0','X1','X2','u549','v549','H549','z549','a549']
NUMERICAL=[]
BASE='H152_P22'


def clean_small(x):return np.where(abs(x)<=1e-12,0.,x)


def profile_series(raw):
    out={}
    for name,ids in raw.groupby('ticker').indices.items():
        q=raw.iloc[ids];y=q.rv.reset_index(drop=True).copy()
        bad=~np.isfinite(y)|(y<=0)
        if name=='IRAO':bad|=q.date.reset_index(drop=True).eq(BAD)
        y[bad]=np.nan
        enough=y.rolling(23,min_periods=23).count().eq(23)
        d=y.to_numpy();o=y.shift(22).to_numpy();m=y.shift().rolling(21,min_periods=21).mean().to_numpy()
        p=d+o+2*m
        u=clean_small((d-o)/p);v=clean_small((d+o-2*m)/p)
        HH=np.sign(u)*np.sign(v)
        z=clean_small(np.sign(d-m)*np.maximum(0.,abs(d-m)-abs(o-m))/p)
        values=np.column_stack([y.rolling(22,min_periods=22).mean(),y.rolling(5,min_periods=5).mean(),y,u,v,HH,z])
        values[~enough]=np.nan;out[name]=values
    return out


def profile_queries(raw,query,profiles=None):
    if profiles is None:profiles=PROFILES[id(raw)]
    dates=pd.DatetimeIndex(query.date.unique()).sort_values();values=np.full((len(dates),17,7),np.nan)
    for j,name in enumerate(TICKERS):
        axis=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date']);pos=axis.searchsorted(dates,side='left')-1
        ready=pos>=0;values[ready,j]=profiles[name][pos[ready]]
    market=np.full((len(dates),17),np.nan)
    for j in range(17):market[:,j]=np.delete(values[:,:,6],j,axis=1).mean(axis=1)
    t=dates.get_indexer(query.date);i=pd.Index(TICKERS).get_indexer(query.ticker)
    result=values[t,i];return query.assign(**dict(zip(FEATURES,np.column_stack([result,market[t,i]]).T)))


def read_raw(end):
    earlier.EARLY_APPROVED=EARLY_APPROVED;earlier.FINAL_APPROVED=FINAL_APPROVED
    raw=earlier.read_raw(end);PROFILES[id(raw)]=profile_series(raw);return raw


def attach(raw,query):return profile_queries(raw,earlier.old.attach(raw,query))
def pairs(raw):return profile_queries(raw,earlier.old.pairs(raw))


def first_min(values):
    values=np.asarray(values,float)
    return np.argmax(values<=np.min(values,axis=-1,keepdims=True)+1e-12,axis=-1)


def relative(y,F):
    return y[:,None]*(1/F-1/F[:,[0]])+np.log(F/F[:,[0]])


LEX=sorted(TICKERS)

def risks(s):
    f=s[['f0','f1','f2']].to_numpy()
    y=s.rv.to_numpy()
    assert np.isfinite(f).all() and (f>0).all() and not s.duplicated(['ticker','tp']).any()
    g=(s.rv/s.f0).groupby(s.tp)
    scale=g.transform('mean').where(g.transform('size')>=2,1.).replace(0.,1.).to_numpy()
    rank=np.sort(f,axis=1,kind='stable')
    result=np.stack([relative(y,f),relative(y,rank),relative(y/scale,rank)],axis=1)
    assert np.isfinite(result).all()
    return result

def assign(s):
    personal=np.zeros((17,3),int)
    if s.empty:return personal,np.zeros(3,int)
    r=risks(s)
    groups=s.groupby('ticker').indices
    means=np.array([r[i].mean(axis=0) for i in groups.values()])
    common=first_min(means.mean(axis=0))
    for j,(name,ids) in enumerate(groups.items()):
        n=len(ids)
        v=means[j] if len(groups)==1 else (n*means[j]+17*np.delete(means,j,axis=0).mean(axis=0))/(n+17)
        personal[LEX.index(name)]=first_min(v)
    return personal,common

def fit(p,cutoff):
    legacy=earlier.legacy_fit(p,cutoff)
    tau=pd.Timestamp(cutoff)-pd.Timedelta(days=126)
    valid=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    valid &= np.isfinite(p[FEATURES]).all(axis=1)
    z=p.loc[valid];nA=np.zeros((3,17),int);nS=nA.copy();cal=np.ones((3,17,3));models={}
    assert z.tp.gt(z.date).all() and z.tp.lt(cutoff).all()
    for hi,h in enumerate(H):
        blocks=[]
        for name,q in z[z.h.eq(h)].groupby('ticker'):
            i=LEX.index(name)
            a=q[q.tp.lt(tau)];s=q[q.date.ge(tau)]
            nA[hi,i]=len(a);nS[hi,i]=len(s)
            if min(len(a),len(s))<22:continue
            assert a.tp.max()<s.date.min()
            c=(22+(a.rv.to_numpy()[:,None]/a[['X0','X1','X2']].to_numpy()).sum(axis=0))/(22+len(a))
            cal[hi,i]=c
            w=s[['ticker','tp','rv']].copy()
            w[['f0','f1','f2']]=s[['X0','X1','X2']].to_numpy()*c
            blocks.append(w)
        models[h]=assign(pd.concat(blocks,ignore_index=True) if blocks else pd.DataFrame())
    return legacy,nA,nS,cal,models

def take(actions,labels,ids):
    return actions[np.arange(len(ids))[:,None],np.arange(3)[None,:],labels[ids]]

def decide(q,model):
    legacy,nA,nS,cal,models=model
    h=q.h.unique().item();hi=H.index(h);i=pd.Index(LEX).get_indexer(q.ticker)
    own,common=models[h]
    D=earlier.controls(q,legacy)[1]
    ok=(nA[hi,i]>=22)&(nS[hi,i]>=22)&np.isfinite(q[FEATURES]).all(axis=1).to_numpy()
    F=np.repeat(D[:,None],3,axis=1)
    F[ok]=q[['X0','X1','X2']].to_numpy()[ok]*cal[hi,i[ok]]
    rank=np.sort(F,axis=1,kind='stable')
    actions=np.stack([F,rank,rank],axis=1)
    V=take(actions,own,i)
    shared=take(actions,np.tile(common,(17,1)),i)
    return V,D,F[:,0],shared,ok,actions,i,np.any(rank!=F,axis=1)

def predict(q,model):
    V,D,_,shared,ok,*_=decide(q,model)
    return V,D,shared,np.repeat(ok[:,None],3,axis=1),np.log(V/shared)

def shifts(q,model,branch):
    V,_,_,_,ok,actions,i,_=decide(q,model)
    h=q.h.unique().item()
    local=model[-1][h][0]
    for shift in range(1,17):
        moved=np.roll(local,-shift,axis=0)
        np.testing.assert_array_equal(np.sort(moved,axis=0),np.sort(local,axis=0))
        v=take(actions,moved,i)
        np.testing.assert_array_equal(v[~ok],V[~ok])
        l=pd.DataFrame(loss(q.rv.to_numpy()[:,None],v)).groupby(i).mean().mean()
        for j,k in enumerate(K):
            yield dict(branch=branch,h=h,k=k,shift=shift,m17=l[j],changed_names=int((local[:,j]!=moved[:,j]).sum()),changed_rows=int((abs(np.log(v[:,j]/V[:,j]))>1e-12).sum()))
def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True);rows=[];diagnostics=[];parts=[];moves=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            z=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            for h in H:
                q=z.loc[z.h.eq(h)&z.rv.gt(0)]
                x,D,f0,shared,ok,actions,idx,reordered=decide(q,model)
                rates=np.column_stack([q.B,D,f0,shared,x])
                values=loss(q.rv.to_numpy()[:,None],rates)
                scores=pd.DataFrame(values).groupby(idx).mean().mean()
                for j,k in enumerate(K):
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int((z.h.eq(h)&z.rv.eq(0)).sum()),base=scores[0],model=scores[j+6],delta=scores[j+6]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[j+3]))
                if block==str(year):
                    moves.extend(shifts(q,model,branch))
                    for j,rule in zip((1,3,6,7,8),['C','I','P5','P22','P63']):parts.append(dict(branch=branch,h=h,rule=rule,**decomposition(q,rates[:,j])))
                    own,common=model[-1][h]
                    for ni,name in enumerate(LEX):
                        sel=(idx==ni)&ok;hi=H.index(h)
                        for j,k in enumerate(K):
                            diagnostics.append(dict(branch=branch,h=h,ticker=name,k=k,n_a=model[1][hi,ni],n_s=model[2][hi,ni],available=int(sel.sum()),j=own[ni,j],common=common[j],changed=int((abs(np.log(x[sel,j]/shared[sel,j]))>1e-12).sum()),reordered=int(reordered[sel].sum())))
            print('EARLY',branch,block,flush=True)
    for name,table in [('validation',rows),('diagnostics',diagnostics),('decomposition',parts),('transfer',moves),('sources',CLOCK_SOURCES),('component_sources',COMPONENT_SOURCES),('INPUTS',INPUTS)]:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False)

@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_550/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_550/REZ.csv').is_file()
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
def forecasts(period,h,n=550):
    assert FINAL_APPROVED and n==550
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H550_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_550/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):
            np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_550/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[550]=rules
    previous.metrics.audit(550,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[550]=rules;previous.core.binding.retained_baseline(550);previous.metrics.old.rmse_comparison(550)
    for rule in rules:previous.metrics.old.benchmark_tables(550,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_550/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_550.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_550.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_550.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(ROOT/'proverka/COMPONENT_SOURCES_550.csv',index=False)
    print('550 CHANNELS PASS; separate method fallbacks verified',flush=True)



if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
