"""Independent daily T011 audit; no strategy, signal or bar execution imports."""
import sys,json,hashlib,math
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
BASE=ROOT/'docs/plany/trend'
TICKERS=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
TARGET={'S3':(.62,16.4,34.9,51.6),'S4':(.92,14.8,28.,52.2)}
TRAIN_RF=BASE/'t011/peer'/'train_report_rf.json'
TRAIN_RF_SHA='ef0bda75f667577401826562c9c807aa1c16d4c011949fc8f9484c3fd2bea4da'
MAIN_RF=BASE/'a_itog/stavka_dissertacii.csv'
MAIN_RF_SHA='6b220f114359893b50bd6e595f5ba1df8976d448998f999595f55d665dac06c7'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(ok,msg):
    if not ok:raise ValueError(msg)
def load(p,start,end):
    p=Path(p);need(p.resolve().is_relative_to(BASE.resolve()) and not p.is_symlink(),'trend saved artifact only, no RAW alias')
    q=pd.read_parquet(p,columns=['date','ticker','pos','g_close','g_next','cost','entries','scale'],filters=[('date','>=',pd.Timestamp(start)),('date','<=',pd.Timestamp(end))]);d=pd.to_datetime(q.date)
    need(len(q)>0 and d.dt.tz is None and (d==d.dt.normalize()).all(),'naive daily clock')
    need(not q.duplicated(['date','ticker']).any() and set(q.ticker)==set(TICKERS),'original17 identity')
    need(np.isfinite(q[['pos','g_close','g_next','cost','entries','scale']].to_numpy(float)).all() and (q.scale==17/3).all(),'finite native/scale')
    need((q.pos>=0).all() and (q.cost>=0).all() and (q.entries>=0).all(),'inherited long account')
    return q.assign(date=d.astype('datetime64[ns]')).sort_values(['date','ticker'])
def rates(train):
    p=TRAIN_RF if train else MAIN_RF;need(sha(p)==(TRAIN_RF_SHA if train else MAIN_RF_SHA),'authentic separate RF role')
    if train:
        x=json.loads(p.read_bytes());need(x['version']=='TRAIN49_REPORT_RF_SNAPSHOT_V1' and x['cutoff']=='2021-12-30','TRAIN RF schema');s=pd.Series(x['values'],index=pd.to_datetime(x['dates']),dtype=float)
    else:x=pd.read_csv(p);s=pd.Series(x.stavka_annual.values,index=pd.to_datetime(x.date))
    need(s.index.is_unique and s.index.is_monotonic_increasing and np.isfinite(s.values).all(),'RF finite/order');return s
def metrics(q,rate,years,gross='g_close'):
    dates=pd.DatetimeIndex(sorted(q.date.unique()));net=pd.DataFrame(0.,index=dates,columns=TICKERS);p=net.copy();per=[]
    for t in TICKERS:
        g=q[q.ticker==t].sort_values('date');need(len(g)>=30,'>=30 native days for every original ticker');x=(g[gross]-g.cost).to_numpy();position=g.pos.to_numpy();active=abs(position)>0
        net.loc[g.date,t]=x;p.loc[g.date,t]=abs(position);equity=np.cumsum(x/(17/3));depth=float(max(np.maximum.accumulate(equity)-equity))
        per.append(dict(ticker=t,return_calendar=round(float(x.sum())*100/years,2),return_unrounded=float(x.sum())*100/years,dd=-round(depth*100,2),wr=round(float((x[active]>0).mean())*100,1) if active.any() else 0.,days=len(g)))
    n=net.sum(axis=1).to_numpy()/17;exposure=p.sum(axis=1).to_numpy()/17
    need(float(p.max().max())/17<=.5+1e-9,'stock cap')
    if np.max(exposure)>1+1e-9:
        need(REJECTED,'inherited caps')
    rr=rate.reindex(dates).ffill().bfill().to_numpy();need(np.isfinite(rr).all(),'RF alignment');cd=np.r_[1.,np.diff(dates.values).astype('timedelta64[D]').astype(float)]
    total=n+np.maximum(0,1-exposure)*rr/365*cd-np.maximum(0,exposure-1)*(rr+.02)/365;excess=total-rr/365*cd
    sd=float(np.std(total,ddof=1));sh=float(excess.mean()*np.sqrt(252)/sd) if sd>1e-12 else 0.
    avg=lambda k:float(np.mean([r[k] for r in per]))
    return dict(sharpe=round(sh,3),sharpe_exact=sh,ret=avg('return_calendar'),ret_unrounded_diagnostic=avg('return_unrounded'),dd=avg('dd'),wr=avg('wr'),years=years,sessions=len(dates),per_ticker=per)
def count_goals(periods):
    need(set(periods)=={'MAIN','2022_2025'},'two declared periods');rows=[]
    for period in ('MAIN','2022_2025'):
        need(set(periods[period])=={'S3','S4'},'same pair in both periods')
        for s in ('S3','S4'):
            v=periods[period][s];target=TARGET[s]
            for i,k in enumerate(('sharpe','ret','dd','wr')):
                value=float(v[k]);need(math.isfinite(value),'finite goal');margin=target[i]-abs(value) if k=='dd' else value-target[i]
                rows.append(dict(period=period,strategy=s,metric=k,value=value,target=target[i],margin=margin,passed=margin>=0))
    passed=sum(r['passed'] for r in rows)
    return dict(passed=passed,total=16,stop=passed==16,rows=rows)
def bootstrap(months,affected):
    rng=np.random.Generator(np.random.PCG64(131));means=[];empty=[]
    for effect,touched in zip(months,affected):
        n=len(effect);starts=rng.integers(0,n,(10000,n//3));idx=(starts[:,:,None]+np.arange(3))%n
        selected=np.asarray(touched,bool)[idx];den=selected.sum(axis=(1,2));num=(np.asarray(effect)[idx]*selected).sum(axis=(1,2))
        value=np.full(10000,-np.inf);np.divide(num,den,out=value,where=den>0);means.append(value);empty.append(int((den==0).sum()))
    lower=float(np.sort(np.minimum(*means))[166]);return dict(lower_quantile=lower if math.isfinite(lower) else None,empty_half_repeats=empty,positive=lower>0,quantile_order_index0=166,replicates=10000,seed=131)
REJECTED=False
def round_check(round_no):
    global REJECTED
    need(60<=round_no<=69,'round60..69');basepath=BASE/'cel/S3-H1-N50-MN-L-f0+xd+hh126a63top3wNu+dv/daily.parquet'
    need(sha(basepath)=='c23902d96518dfbe15d7998a1d25dd104892061e24baa3906e2377a738138c2d','immutable TRAIN control')
    baseline=load(basepath,'2015-01-05','2021-12-30');rate=rates(True);out={}
    for suffix in 'ABC':
        REJECTED=False
        path=BASE/f't012/R{round_no}/{round_no}{suffix}.parquet';digest=sha(path);q=load(path,'2015-01-05','2021-12-30')
        excess=q.groupby('date').pos.sum()/17
        if excess.max()>1+1e-9:
            need('--rejected-diagnostics' in sys.argv,'inherited caps')
            need('capital' in json.loads((path.parent/'result.json').read_text())[path.stem]['fail'],'mandatory refusal')
            REJECTED=True

        a=baseline.set_index(['date','ticker']).sort_index();b=q.set_index(['date','ticker']).sort_index();need(a.index.equals(b.index),'exact original calendar/presence; no fill/crop')
        delta=(b.g_close-b.cost)-(a.g_close-a.cost);changed=((b.pos-a.pos).abs()>1e-12)|(delta.abs()>1e-12)|((b.cost-a.cost).abs()>1e-12)
        dates=pd.DatetimeIndex(a.index.get_level_values('date'));months=dates.to_period('M');effects=[];flags=[];halves={}
        for label,start,end,years in [('full','2015-01-05','2021-12-30',7),('h1','2015-01-05','2018-12-31',4),('h2','2019-01-01','2021-12-30',3)]:
            take=(q.date>=start)&(q.date<=end);base_take=(baseline.date>=start)&(baseline.date<=end)
            cm,bm=metrics(q[take],rate,years),metrics(baseline[base_take],rate,years)
            halves[label]=dict(candidate=cm,control=bm,ret_delta=cm['ret']-bm['ret'],sharpe_next=metrics(q[take],rate,years,'g_next')['sharpe'],control_sharpe_next=metrics(baseline[base_take],rate,years,'g_next')['sharpe'])
            if label!='full':
                ix=(dates>=pd.Timestamp(start))&(dates<=pd.Timestamp(end));fullmonths=pd.period_range(start,end,freq='M')
                e=delta[ix].groupby(months[ix]).sum().reindex(fullmonths,fill_value=0).to_numpy()/17*100;f=changed[ix].groupby(months[ix]).any().reindex(fullmonths,fill_value=False).to_numpy()
                effects.append(e);flags.append(f);halves[label].update(affected_months=int(f.sum()),affected_tickers=len(set(a.index.get_level_values('ticker')[ix&changed.to_numpy()])),monthly_effect_mean_affected=float(e[f].mean()) if f.any() else None)
                halves[label]['coverage_sufficient']=halves[label]['affected_months']>=12 and halves[label]['affected_tickers']>=3
        leave={}
        for year in range(2015,2022):
            c=metrics(q[q.date.dt.year!=year],rate,6);z=metrics(baseline[baseline.date.dt.year!=year],rate,6);leave[str(year)]=dict(ret_delta=c['ret']-z['ret'],candidate=c,control=z)
        need(sha(path)==digest,'candidate after changed')
        out[f'{round_no}{suffix}']=dict(rejected_cap=REJECTED,sha256=digest,metrics=halves,leave_one_year=leave,bootstrap=bootstrap(effects,flags),scope='DAILY_NUMERIC_ONLY_NOT_SIGNAL_TRADE_RECONSTRUCTION',new_models=0)
    need(sha(basepath)=='c23902d96518dfbe15d7998a1d25dd104892061e24baa3906e2377a738138c2d','TRAIN control after changed')
    return dict(round=round_no,candidates=out,status='INDEPENDENT_TRAIN_NUMERIC_CHECK_ONLY')
def control():
    expected={'S3':'884ceec7adf65261c2033c7370a749136f59a6b7ec5b9339c6d239f10df10eec','S4':'bc9218affa45efd9c52829694e8a1ebe622348fc6d1383512668e1d9d9cb3339'}
    for s,h in expected.items():need(sha(BASE/f'proverki/round50/opening131/{s}.parquet')==h,'immutable131 '+s)
    rate=rates(False);periods={};record=json.loads((BASE/'proverki/round50/opening131/RESULT.json').read_bytes())
    for period,end,years in [('MAIN','2026-02-03',4+34/365),('2022_2025','2025-12-31',4)]:
        periods[period]={}
        for s in ('S3','S4'):
            q=load(BASE/f'proverki/round50/opening131/{s}.parquet','2022-01-03',end);v=metrics(q,rate,years);periods[period][s]=v
            old=record['periods']['main' if period=='MAIN' else period][s]
            for k,source in [('sharpe','sharpe'),('ret','ret_calendar'),('dd','dd'),('wr','wr_orig')]:need(abs(v[k]-old[source])<=1e-10,'saved131 mismatch '+k)
    score=count_goals(periods);need(score['passed']==15 and not score['stop'],'131 must be15/16')
    short={}
    for s in ('S3','S4'):
        q=load(BASE/f'proverki/round50/opening131/{s}.parquet','2026-01-01','2026-02-03');need(q.date.nunique()==27,'27sessions2026');short[s]=dict(sessions=27,net_period_pct=float((q.g_close-q.cost).sum())/17*100,annual_Sharpe=None)
    for s,h in expected.items():need(sha(BASE/f'proverki/round50/opening131/{s}.parquet')==h,'immutable131 after '+s)
    return dict(status='PASS_CONTROL131_15_OF16',periods=periods,goals=score,short2026=short,S3_2022_2025_deficit=16.4-periods['2022_2025']['S3']['ret'],RAW_reads=0,new_models=0)
def main():
    arg=sys.argv[1] if len(sys.argv)>1 else 'control';r=control() if arg=='control' else round_check(int(arg));path=HERE/('control131.json' if arg=='control' else arg+'.json')
    text=json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if path.exists():need(path.read_text()==text,'existing result differs; preserved, use explicit revision')
    else:path.write_text(text)
    print(path,r['status'])
if __name__=='__main__':main()
