"""Independent K156–158 reconstruction. No imports from the executor."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import math
import numpy as np
import pandas as pd
from scipy import stats
spec=importlib.util.spec_from_file_location('checked150',Path(__file__).with_name('krugi150_152.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev,lead,ROOT,DATA,inputs=old.prev,old.lead,old.ROOT,old.DATA,old.inputs
RULES={n:('P5','P22','P63') for n in (153,154,155)}
old.RULES.update(RULES)


@lru_cache(None)
def compact_reader():
    spec=importlib.util.spec_from_file_location('independent_compact519',Path(__file__).with_name('compact519.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def saved_frame(n,path):
    if n<519:return pd.read_parquet(path)
    return compact_reader().read(path)


def errors(history,relative=False):
    ratio=history.rv.to_numpy(float)/(history.M.to_numpy(float)*history.L.to_numpy(float)+history.D.to_numpy(float))
    r=np.clip(ratio,.125,8.)
    if not relative:return r
    result=np.full(len(history),np.nan)
    for tp,ix in history.groupby('tp',sort=False).indices.items():
        ticker=history.iloc[ix].ticker.to_numpy()
        if len(set(ticker))!=len(ticker):raise ValueError('More than one h1 fact per ticker and target date')
        for j,i in enumerate(ix):
            peer=np.flatnonzero(ticker!=ticker[j]);peer=peer[np.isfinite(r[np.asarray(ix)[peer]])]
            if len(peer)>=12:result[i]=r[i]/np.median(r[np.asarray(ix)[peer]])
    return result


def extra(history,query,n,k):
    """Fixed query set; filter maturity before each prefix selection."""
    values=errors(history,n==155);eligible=np.isfinite(values)
    result=np.ones(len(query));half_life=63 if n==153 else 22
    for ticker,ix in query.groupby('ticker',sort=False).indices.items():
        rows=np.flatnonzero(eligible&(history.ticker.to_numpy()==ticker))
        rows=rows[np.argsort(history.tp.to_numpy()[rows],kind='stable')]
        if not len(rows):continue
        tp=history.tp.to_numpy()[rows];origin=tp[0];dates=query.iloc[ix].date.to_numpy()
        count=np.searchsorted(tp,dates,side='left')
        x=values[rows]
        plain=(k+np.r_[0.,np.cumsum(x)][count])/(k+count)
        days=(tp-origin)/np.timedelta64(1,'D');age=(dates-origin)/np.timedelta64(1,'D')
        exponential=np.exp2(days/half_life)
        weighted=np.r_[0.,np.cumsum(exponential*x)][count]*np.exp2(-age/half_life)
        frequency=np.r_[0.,np.cumsum(exponential)][count]*np.exp2(-age/half_life)
        recent=(k+weighted)/(k+frequency)
        result[ix]=recent/plain
    return result


@lru_cache(None)
def prior(period,h):
    raw=prev.source(period,h).assign(period_tag=period);events,prices=inputs()
    return old.forecasts(raw,h,152,events,prices)


def forecasts(period,h,n):
    bases=prior(period,h);history=old.support(period,h if n==153 else 1);out={}
    for rule in RULES[n]:
        p=bases[rule].copy();p['U']=extra(history,p,n,int(rule[1:]))
        p[f'H{n}_{rule}']=p[f'H152_{rule}']*np.sqrt(p.U)
        out[rule]=p
    return out


def dm_stats(p,name,h):
    ratio=p.rv/p[name];hybrid=ratio-1-np.log(ratio)
    ratio=p.rv/p.f_harj;reference=ratio-1-np.log(ratio)
    d=((reference-hybrid)/(17*p.groupby('ticker').ticker.transform('size'))).groupby(p.date).sum().to_numpy()
    T=len(d);lag=max(h-1,int(4*(T/100)**(2/9)));c=d-d.mean()
    lrv=(np.dot(c,c)+2*sum((1-i/(lag+1))*np.dot(c[i:],c[:-i]) for i in range(1,lag+1)))/T
    z=d.mean()/np.sqrt(lrv/T);zh=z*np.sqrt((T+1-2*h+h*(h-1)/T)/T)
    return dict(T=T,lag=lag,mean_d=d.mean(),lrv=lrv,dm=z,p2=2*stats.norm.sf(abs(z)),p1=stats.norm.sf(z),
        dm_hln=zh,p2_hln=2*stats.t.sf(abs(zh),T-1),p1_hln=stats.t.sf(zh,T-1))


def audit(n,predict=None,rules=None,extra_columns=('U',)):
    predict=forecasts if predict is None else predict
    rules=RULES[n] if rules is None else rules
    root=ROOT/f'krug_{n}';data=DATA/f'krug_{n}'
    rez=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo'])
    dm=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo'])
    err=pd.read_csv(root/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    cover=pd.read_csv(root/'COVERAGE.csv').set_index(['h','period','pravilo'])
    papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['h','period','pravilo','ticker'])
    annual=pd.read_csv(root/'PO_GODAM.csv').set_index(['h','period','pravilo','year'])
    probabilities={};checked=0;maximum=0.
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            predicted=predict(period,h,n)
            for rule,p in predicted.items():
                name=f'H{n}_{rule}';saved=saved_frame(n,data/f'{name}_{period}_h{h}.parquet')
                pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],saved[['ticker','date','tp','rv']],check_exact=True)
                for col in (name,'baseline','baseline_reference','M','D','L','state','w','C',*extra_columns):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                assert cover.loc[(h,period,name),'n']==len(p)
                assert cover.loc[(h,period,name),'changed']==saved[name].ne(saved.baseline_reference).sum()
                for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                    key=(h,label,name)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name),rez.loc[key,'m17'],rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name)-prev.a.old.qlike(g,'baseline_reference'),rez.loc[key,'delta_vs_H44_W75'],rtol=1e-10,atol=1e-14)
                    probabilities[key]=dm_stats(g,name,h)
                    for field,value in probabilities[key].items():
                        np.testing.assert_allclose(value,dm.loc[key,field],rtol=1e-9,atol=1e-13,err_msg=str((key,field)))
                    np.testing.assert_allclose([np.sqrt(np.mean((g[name]-g.rv)**2)),np.mean(abs(g[name]-g.rv))],err.loc[key,['rmse','mae']],rtol=1e-12,atol=1e-14)
                for ticker,g in p.groupby('ticker'):
                    np.testing.assert_allclose(prev.a.old.qlike(g,name),papers.loc[(h,period,name,ticker),'qlike'],rtol=1e-12,atol=1e-14)
                for year,g in p.groupby(p.date.dt.year):
                    np.testing.assert_allclose(prev.a.old.qlike(g,name),annual.loc[(h,period,name,year),'m17'],rtol=1e-12,atol=1e-14)
            print('PASS',n,period,h,flush=True)
    for rule in rules:
        name=f'H{n}_{rule}'
        for periods,suffix in [(['full'],'holm3'),(['extended'],'holm3'),(['full','T2019','full_bez2022'],'holm9')]:
            keys=[(h,p,name) for p in periods for h in (1,5,22)]
            for field in ('p2','p1','p2_hln','p1_hln'):
                col=f'{field}_{suffix}'
                if col in dm:
                    if periods==['extended'] and field!='p2':
                        assert all(pd.isna(dm.loc[k,col]) for k in keys)
                        continue
                    np.testing.assert_allclose(prev.a.old.holm([probabilities[k][field] for k in keys]),[dm.loc[k,col] for k in keys],rtol=1e-9,atol=1e-13)
        for label in ('T2019','full_bez2022','extended'):
            for h in (1,5,22):
                for field in ('p2','p1','p2_hln','p1_hln'):
                    if label!='extended':assert pd.isna(dm.loc[(h,label,name),field+'_holm3'])
                    else:assert pd.isna(dm.loc[(h,label,name),field+'_holm9'])
    lead.audit_registry(n)
    print(n,checked,'comparisons; max',maximum,'QLIKE/DM-NW/HLN/Holm/metrics/registries PASS',flush=True)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('n',nargs='*',type=int,choices=RULES)
    parser.add_argument('--benchmarks',action='store_true');args=parser.parse_args()
    for n in args.n or RULES:
        audit(n);old.rmse_comparison(n)
        if args.benchmarks:
            for rule in RULES[n]:old.benchmark_tables(n,rule)


if __name__=='__main__':main()
