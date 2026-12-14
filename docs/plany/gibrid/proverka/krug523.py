"""K526, from card and independent 522/A522."""
from math import fsum
import krug522 as old
from krug522 import (np,pd,Path,ROOT,DATA,TICKERS,K,BAD,loss,load,prior,hashlib,audit,
                     control,compact519,lru_cache,argparse,H)

OUT=ROOT/'proverka/early_523'
EARLY_APPROVED=False
FINAL_APPROVED=False
INPUTS=[]
PARTS=old.PARTS+['g','a']
SIGNALS=['z5','z22','z63']


def intervals(bars):
    parts=audit.bars(bars).rename(columns={'first':'O','inner':'I','am':'M','mid':'L','pm':'E','extra_window':'W'})
    d=bars.groupby(bars.timestamp.dt.normalize()).agg(o=('open','first'),c=('close','first'),last=('close','last'))
    d['g']=np.log(d.o/d['last'].shift())
    d['a']=np.log(d.c/d.o).where(d.g.notna())
    p=parts.join(d[['g','a']])
    known=p.g.notna()
    assert not audit.mismatch(p.O[known],(p.g[known]+p.a[known])**2).any()
    return p


def signs(g,a):
    x=g*a
    valid=np.isfinite(x)
    z=np.full((len(x),3),np.nan)
    z[:,0]=np.sign(x)
    z[valid,1]=(g[valid]**2>a[valid]**2)
    if len(x)>=22:
        z[21:,2]=np.sign([fsum(s) for s in np.lib.stride_tricks.sliding_window_view(x,22)])
    return z


def states(raw,query):
    q=old.states(raw,query)
    data=np.full((len(q),3),np.nan)
    for name,i in q.groupby('ticker').indices.items():
        b=raw[raw.ticker.eq(name)].sort_values('date')
        d=b.date.searchsorted(q.iloc[i].date,side='left')-1
        z=signs(b.g.to_numpy(),b.a.to_numpy())
        data[i[d>=0]]=z[d[d>=0]]
    q[SIGNALS]=data
    return q


def pairs(raw):
    p=old.pairs(raw)
    q=states(raw,raw[['ticker','date']])
    p=p.merge(q[['ticker','date',*SIGNALS]],on=['ticker','date'],validate='many_to_one')
    return p.merge(raw[['ticker','date','g','a']].rename(columns={'date':'tp'}),on=['ticker','tp'],validate='many_to_one')


def group(q,s):
    i,x=old.mapping(q)
    return 3*(i+x[:,1])+1+q[s].to_numpy(dtype=int)


def matrices(g,S):
    count=np.bincount(g,minlength=306).reshape(3,17,6,1)
    r=np.stack([np.bincount(g,weights=s,minlength=306) for s in S.T],axis=-1).reshape(3,17,6,3)
    global_mean=(r.sum(1,keepdims=True)+np.array([5.5,5.5,0.]))/(count.sum(1,keepdims=True)+22)
    result=((r+22*global_mean)/(count+22)).reshape(306,3)
    l,r,c=result.T
    assert (l>0).all() and (r>0).all()
    assert np.all(c*c<=l*r*(1+1e-10)+1e-14)
    spectrum=np.linalg.eigvalsh(result[:,[0,2,2,1]].reshape(-1,2,2))
    assert np.all(spectrum[:,0]>=-(1e-14+1e-10*l*r)/spectrum[:,1])
    return result


def fit(p,cutoff):
    ref=old.fit(p,cutoff)
    good=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p[good]
    v0=control.predict(z,ref[0])[0][:,1]
    g,a=z.g.to_numpy(),z.a.to_numpy()
    S=np.column_stack([g*g,a*a,g*a])/v0[:,None]
    assert np.isfinite(S).all()
    table=[]
    for s in SIGNALS:
        avail=z[s].notna()
        table.append(matrices(group(z[avail],s),S[avail]))
    return ref,table


def predict(q,model):
    ref,table=model
    baseline,_,v0,_,_=old.predict(q,ref)
    C=baseline[:,0]
    V=np.tile(C[:,None],3)
    D=V.copy()
    cross=np.full_like(D,np.nan)
    i,x=old.mapping(q)
    inner=ref[1][2,i+x[:,2]]
    for j,s in enumerate(SIGNALS):
        ok=q[s].notna().to_numpy()
        left,right,c=table[j][group(q[ok],s)].T
        cross[ok,j]=2*c
        diag=inner[ok]+left+right
        V[ok,j]=(diag+2*c)*v0[ok]
        D[ok,j]=diag*v0[ok]
    for v in [V,D]:
        available=v[q.B.notna()]
        assert (available>0).all() and np.isfinite(available).all()
    return V,C,v0,cross,D

def read_raw(end):
    assert EARLY_APPROVED or FINAL_APPROVED
    if not FINAL_APPROVED:
        assert pd.Timestamp(end)<=pd.Timestamp('2018-12-31')
    prior.EARLY_APPROVED=EARLY_APPROVED
    prior.FINAL_APPROVED=FINAL_APPROVED
    raw=prior.read_raw(end)
    sha=hashlib.sha256(pd.util.hash_pandas_object(raw,index=False).to_numpy().tobytes()).hexdigest()
    directory=ROOT/'proverka'
    ref=pd.read_csv(directory/('INPUTS_519.csv' if FINAL_APPROVED else 'early_519/INPUTS.csv')).set_index('end')
    row=ref.loc[end]
    assert row.sha256==sha and row.rows==len(raw)
    INPUTS.append(dict(end=end,rows=len(raw),first=raw.date.min(),last=raw.date.max(),sha256=sha))
    ainputs=pd.read_csv(audit.OUT/'inputs.csv').set_index(['end','ticker'])
    pieces=[]
    for name in TICKERS:
        path=audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
        bars=audit.read(path,['timestamp','open','close'],end)
        known=ainputs.loc[(end,name)]
        assert audit.sha(bars)==known.bar_sha256 and len(bars)==known.rows and known.panel_sha256==sha
        parts=intervals(bars)
        pieces.append(parts[['rv',*PARTS]].assign(ticker=name).rename_axis('date').reset_index())
    result=raw.merge(pd.concat(pieces),on=['ticker','date'],suffixes=('','_independent'),how='outer',validate='one_to_one')
    assert len(result)==len(raw) and not audit.mismatch(result.rv_independent,result.rv).any()
    return result.drop(columns='rv_independent').sort_values(['ticker','date']).reset_index(drop=True)


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        p=pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            q=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            X,V,q["V0"],cross,D=predict(q,model)
            q['V']=V
            for j,k in enumerate(K):
                q['estimate']=X[:,j]
                q['D']=D[:,j]
                change=np.log(X[:,j]/D[:,j])
                for h in H:
                    x=q.loc[q.h.eq(h)&q.rv.gt(0)]
                    assert (x.estimate>0).all()
                    def score(name):
                        return x.assign(loss=loss(x.rv,x[name])).groupby('ticker').loss.mean().mean()
                    base=score('B');estimate=score('estimate')
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(x),names=x.ticker.nunique(),
                                     zeros=int((q.h.eq(h)&q.rv.eq(0)).sum()),base=base,model=estimate,
                                     delta=estimate-base,control=score('V'),v0=score('V0'),diagonal=score('D')))
                    if block==str(year):
                        for ticker in TICKERS:
                            idx=(q.ticker.eq(ticker)&q.h.eq(h)&q.rv.gt(0)).to_numpy()
                            up=int((change[idx]>1e-12).sum())
                            down=int((change[idx]<-1e-12).sum())
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=int(idx.sum()),available=int(np.isfinite(cross[idx,j]).sum()),up=up,down=down,
                                                    cross=float(np.nanmean(cross[idx,j])) if np.isfinite(cross[idx,j]).any() else 0.))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_523/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_523/REZ.csv').is_file()
    return fit(final_history(period)[1],cutoff)


def levels(raw,p,query,U,period):
    q=states(raw,query[['ticker','date','h']])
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
def forecasts(period,h,n=523):
    assert FINAL_APPROVED and n==523
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H523_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_523/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_523/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[523]=rules
    previous.metrics.audit(523,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[523]=rules;previous.core.binding.retained_baseline(523);previous.metrics.old.rmse_comparison(523)
    for rule in rules:previous.metrics.old.benchmark_tables(523,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_523/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_523.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_523.csv',index=False)
    print('523 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
