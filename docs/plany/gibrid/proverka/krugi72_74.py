"""Independent publication-version calendar and causal weekend calibration."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('old51',Path(__file__).with_name('krugi51_53.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev=old.prev;lead=old.lead;ROOT=old.ROOT
RULES={72:('ALL','PUBLIC','KNOWN'),73:('SAT','FIRST','JOINT'),74:('LOG','STOCK','RECENT')}
inputs=old.inputs


@lru_cache(None)
def facts():
    root=ROOT/'calendar_g005';parts=[]
    for tag in ('WEEKEND_RULES','DAY_OVERRIDES','TICKER_STARTS'):
        p=pd.read_csv(root/f'{tag}.csv',keep_default_na=False)
        p['pub']=pd.to_datetime(p.published_at_msk,utc=True).dt.tz_convert('Europe/Moscow').dt.tz_localize(None)
        parts.append(p.sort_values('pub',kind='stable'))
    volume=pd.read_parquet(prev.PRICE,columns=['ticker','date','volume'],filters=[('date','>=',pd.Timestamp('2025-03-01')),('date','<=',pd.Timestamp('2026-02-03'))])
    volume=volume.loc[volume.date.dt.dayofweek.ge(5)&volume.volume.gt(0),['ticker','date']]
    return (*parts,volume)


def schedule(keys,h,mode,source=None):
    rules,overrides,owners,volumes=facts() if source is None else source
    origin=pd.Timestamp('2025-03-01');limit=pd.Timestamp('2026-02-28');dates=pd.date_range('2025-01-01','2026-04-30');output=[];cache={}
    for row in keys.itertuples():
        t=row.date
        if t<pd.Timestamp('2025-01-01'):
            output.append((t+pd.offsets.BDay(h),False,False));continue
        vr=rules.loc[rules.pub.lt(t)];vd=overrides.loc[overrides.pub.lt(t)]
        owner=owners.loc[owners.ticker.eq(row.ticker)&owners.pub.lt(t)]
        start=pd.Timestamp(owner.start_date.iloc[0]) if len(owner) else pd.Timestamp.max
        if mode=='ALL' or (mode=='KNOWN' and ((volumes.ticker.eq(row.ticker)&volumes.date.lt(t)).any())):start=origin
        key=(t,start)
        if key not in cache:
            main=dates.dayofweek.to_numpy()<5;weekend=np.zeros(len(dates),bool)
            for r in vr.itertuples():
                mask=(dates>=max(origin,pd.Timestamp(r.effective_from)))&(dates<=min(limit,pd.Timestamp(r.effective_to)))&np.isin(dates.dayofweek,[int(d) for d in r.weekdays.split('|')])
                (main if r.session_type=='main' else weekend)[mask]=bool(r.session_open)
            for r in vd.itertuples():
                day=pd.Timestamp(r.date)
                if origin<=day<=limit:(main if r.session_type=='main' else weekend)[dates==day]=bool(r.session_open)
            special=weekend&(dates>=start);eligible=np.flatnonzero((dates>t)&(main|special));i=eligible[h-1]
            cache[key]=(dates[i],bool(special[i]),bool(special[i] and not special[i-1]))
        output.append(cache[key])
    return pd.DataFrame(output,columns=['Q','special','first'])


def ratios(p,labels,logged=False,recent=None):
    total=np.zeros(len(p));count=np.zeros(len(p));r=(p.rv/p.baseline).to_numpy()
    for label in pd.Series(labels).dropna().unique():
        mask=np.asarray(labels==label);good=mask&np.isfinite(r)&(r>0)
        v=np.log(r[good]) if logged else r[good]
        table=pd.DataFrame({'tp':p.tp.to_numpy()[good],'v':v}).groupby('tp').v.agg(['sum','count']).sort_index()
        for date,ix in p.loc[mask].groupby('date').groups.items():
            available=table.loc[table.index<date]
            if recent:available=available.tail(recent)
            total[list(ix)]=available['sum'].sum();count[list(ix)]=available['count'].sum()
    return total,count


def forecasts(rows,h,n,events,prices):
    original=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=original.H44_W75
    schedules={};out={}
    for rule in RULES[n]:
        mode=rule if n==72 else 'KNOWN'
        if mode not in schedules:schedules[mode]=schedule(p[['ticker','date']],h,mode)
        cal=schedules[mode];labels=pd.Series(0.,index=p.index)
        if rule=='SAT':labels=cal.Q.dt.dayofweek.where(cal.Q.dt.dayofweek.ge(5),-1)
        elif rule=='FIRST':labels=cal['first'].astype(int)
        elif rule=='JOINT':labels=p.date.dt.dayofweek.ge(5).astype(int)
        labels=labels.where(cal.special)
        total,count=ratios(p,labels,logged=rule=='LOG',recent=8 if rule=='RECENT' else None)
        m=np.exp(total/(count+17)) if rule=='LOG' else (total+17)/(count+17)
        if rule=='STOCK':
            stock,num=ratios(p,p.ticker.where(cal.special));m=(stock+17*m)/(num+17)
        value=p.copy();value[['Q','special','first']]=cal;value['M']=m;value['used']=count.astype(int)
        value[f'H{n}_{rule}']=p.baseline_reference+(m-1)*p.baseline;out[rule]=value
    return out


def audit(n):
    events,prices=inputs();root=ROOT/f'krug_{n}';data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
    manifest=pd.read_csv(root/'CALENDAR_MANIFEST.csv').set_index('source')
    for path in sorted((ROOT/'calendar_g005').glob('*.csv')):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest.loc[path.name,'sha256']
    rez=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo'])
    dm=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo'])
    err=pd.read_csv(root/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    cover=pd.read_csv(root/'COVERAGE.csv').set_index(['h','period','pravilo'])
    papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['h','period','pravilo','ticker'])
    annual=pd.read_csv(root/'PO_GODAM.csv').set_index(['h','period','pravilo','year'])
    pvalues={};checked=0;maximum=0.
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            raw=prev.source(period,h).assign(period_tag=period);p_all=forecasts(raw,h,n,events,prices)
            for rule in RULES[n]:
                p=p_all[rule];name=f'H{n}_{rule}';saved=pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
                for col in (name,'baseline','baseline_reference','M'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                for col in ('Q','special','first','used'):np.testing.assert_array_equal(p[col],saved[col])
                assert cover.loc[(h,period,name),'changed']==p[name].ne(p.baseline_reference).sum()
                for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                    key=(h,label,name)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name),rez.loc[key,'m17'],rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name)-prev.a.old.qlike(g,'baseline_reference'),rez.loc[key,'delta_vs_H44_W75'],rtol=1e-10,atol=1e-14)
                    pvalues[key]=prev.a.old.pvalue(g,name,h)
                    np.testing.assert_allclose(pvalues[key],dm.loc[key,'p2'],rtol=1e-10,atol=1e-14)
                    np.testing.assert_allclose([np.sqrt(np.mean((g[name]-g.rv)**2)),np.mean(abs(g[name]-g.rv))],err.loc[key,['rmse','mae']],rtol=1e-12,atol=1e-14)
                for ticker,g in p.groupby('ticker'):np.testing.assert_allclose(prev.a.old.qlike(g,name),papers.loc[(h,period,name,ticker),'qlike'],rtol=1e-12,atol=1e-14)
                for year,g in p.groupby(p.date.dt.year):np.testing.assert_allclose(prev.a.old.qlike(g,name),annual.loc[(h,period,name,year),'m17'],rtol=1e-12,atol=1e-14)
    for rule in RULES[n]:
        name=f'H{n}_{rule}'
        for periods,col in [(['full'],'p2_holm3'),(['extended'],'p2_holm3'),(['full','T2019','full_bez2022'],'p2_holm9')]:
            keys=[(h,p,name) for p in periods for h in (1,5,22)]
            np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in keys]),[dm.loc[k,col] for k in keys],rtol=1e-10,atol=1e-14)
    lead.audit_registry(n)
    print(n,checked,'forecast/input/addition comparisons; maximum',maximum,'QLIKE/DM/Holm/metrics/coverage: PASS')


if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or [72,73,74]:audit(n)
