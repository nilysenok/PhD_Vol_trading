"""Independent schedules predicted only from completed past weekends."""
from pathlib import Path
import importlib.util
import hashlib
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('lead',Path(__file__).with_name('krugi45_47.py'))
lead=importlib.util.module_from_spec(spec);spec.loader.exec_module(lead)
prev=lead.prev;ROOT=prev.ROOT
RULES={51:('N1','N2','N4'),52:('MON','FRI','BOTH'),53:('N1','N2','N4')}


def inputs():return lead.inputs()


def calendar(period):
    parts=['full','Y2026'] if period=='extended' else [period];dates=[]
    for tag in parts:
        root=prev.a.a.SOURCE.parent/('ryady_2026' if tag=='Y2026' else 'ryady')
        path=root/f'HARJ_{prev.a.a.NAMES[1]}_{"" if tag=="full" else tag+"_"}h1.parquet'
        dates.extend(pd.read_parquet(path,columns=['date']).date.to_list())
    return pd.DatetimeIndex(sorted(set(dates)))


def schedule(dates,h,n,history):
    known=set(pd.DatetimeIndex(history));cache={};out=[];modes=[]
    for value in dates:
        date=pd.Timestamp(value)
        if date not in cache:
            earlier=date-pd.Timedelta(days=1)
            sunday=earlier-pd.Timedelta(days=(earlier.dayofweek+1)%7)
            all_days=all((sunday-pd.Timedelta(days=7*i)) in known and (sunday-pd.Timedelta(days=7*i+1)) in known for i in range(n))
            target=date+pd.Timedelta(days=h) if all_days else pd.Timestamp(np.busday_offset(np.datetime64(date.date()),h,roll='backward'))
            cache[date]=(target,all_days)
        target,mode=cache[date];out.append(target);modes.append(mode)
    return pd.DatetimeIndex(out),np.asarray(modes)


def multiplier(p,base,cells):
    values=np.ones(len(p));dates=pd.DatetimeIndex(sorted(p.tp.unique()),name='tp')
    for cell in sorted(pd.Series(cells).dropna().unique()):
        ratio=pd.Series(p.rv.to_numpy()/base).where(np.asarray(cells)==cell)
        hist=pd.DataFrame({'tp':p.tp,'ratio':ratio}).groupby('tp').ratio.agg(['sum','count']).reindex(dates,fill_value=0).rolling(252,min_periods=1).sum()
        past=prev.a.old.past_table(p,hist)
        mask=(np.asarray(cells)==cell)&past['count'].ge(170).to_numpy()
        values[mask]=((past['sum']+170)/(past['count']+170)).to_numpy()[mask]
    return values


def dividend(p,q,events):
    out=np.zeros(len(p));dates=p.date.to_numpy(dtype='datetime64[D]');q=np.asarray(q,dtype='datetime64[D]')
    for ev in events.itertuples():
        active=p.ticker.eq(ev.ticker)&p.date.ge(ev.known)
        approved=p.date.lt(ev.stop)|(ev.status=='утверждена')
        record=np.busday_offset(np.datetime64(ev.record.date()),0,roll='backward')
        exdate=np.where(dates<np.datetime64('2023-07-31'),np.busday_offset(record,-1),record)
        mask=active.to_numpy()&approved.to_numpy()&(q==exdate)
        if mask.any():
            assert np.isfinite(p.price[mask]).all()
            y=ev.dps/p.price.to_numpy()[mask];assert ((y>=0)&(y<1)).all();out[mask]+=y*y
    return out


def forecast(rows,h,n,events,prices,history=None):
    p=rows.reset_index(drop=True).copy();hist=calendar(p.period_tag.iloc[0]) if history is None else history
    prior=lead.status.forecast(p,h,44,events,prices)
    term=prior.add_W75.to_numpy();base=(.25*p.f_harj+.75*p.B).to_numpy()
    p['price']=prior.price;p['price_date']=prior.price_date;p['projected_date']=prior.projected_date
    p['baseline']=base;p['baseline_reference']=base+term
    for rule in RULES[n]:
        count=2 if n==52 else int(rule[-1]);q,mode=schedule(p.date,h,count,hist);day=q.dayofweek.to_numpy()
        if n==53:
            value=base;addition=dividend(p,q,events);mult=np.ones(len(p))
        else:
            if n==51:eligible=np.isin(day,[5,6])
            else:eligible=mode&np.isin(day,{'MON':[0],'FRI':[4],'BOTH':[0,4]}[rule])
            cells=np.where(eligible,day,np.nan);mult=multiplier(p,base,cells);value=base*mult;addition=term
        p['add_'+rule]=addition;p[f'H{n}_{rule}']=value+addition
        p['calendar_Q_'+rule]=q;p['calendar_all_'+rule]=mode;p['multiplier_'+rule]=mult
    return p


def audit(n):
    events,prices=inputs();root=ROOT/f'krug_{n}';data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
    manifest=pd.read_csv(root/'MANIFEST.csv')
    for i,frame in enumerate([events,prices.sort_values(['ticker','date'])]):
        assert hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()==manifest.sha256.iloc[i]
    cm=pd.read_csv(root/'CALENDAR_MANIFEST.csv').set_index('period')
    cd=pd.read_csv(root/'CALENDAR_DATES.csv')
    for period in ('full','T2019','extended'):
        dates=[date.strftime('%Y-%m-%d') for date in calendar(period)]
        assert cd.loc[cd.period.eq(period),'date'].tolist()==dates
        assert len(dates)==cm.loc[period,'n_dates']
        assert hashlib.sha256(('\n'.join(dates)+'\n').encode()).hexdigest()==cm.loc[period,'sha256_dates']
    rez=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo'])
    dm=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo'])
    err=pd.read_csv(root/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    cover=pd.read_csv(root/'COVERAGE.csv').set_index(['h','period','pravilo'])
    papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['h','period','pravilo','ticker'])
    annual=pd.read_csv(root/'PO_GODAM.csv').set_index(['h','period','pravilo','year'])
    pvalues={};checked=0;maximum=0.
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            raw=prev.source(period,h).assign(period_tag=period);p=forecast(raw,h,n,events,prices)
            for rule in RULES[n]:
                name=f'H{n}_{rule}';saved=pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
                for col in (name,'baseline','baseline_reference','price',f'add_{rule}'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                np.testing.assert_array_equal(p.price_date,saved.price_date)
                np.testing.assert_array_equal(p.projected_date,saved.projected_date)
                np.testing.assert_array_equal(p['calendar_Q_'+rule],saved['calendar_Q_'+rule])
                np.testing.assert_array_equal(p['calendar_all_'+rule],saved['calendar_all_'+rule])
                np.testing.assert_allclose(p['multiplier_'+rule],saved['multiplier_'+rule],rtol=1e-12,atol=1e-14)
                assert cover.loc[(h,period,name),'events']==80
                assert cover.loc[(h,period,name),'changed']==p[f'add_{rule}'].gt(0).sum()
                for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                    key=(h,label,name)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name),rez.loc[key,'m17'],rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name)-prev.a.old.qlike(g,'baseline'),rez.loc[key,'delta'],rtol=1e-10,atol=1e-14)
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
    for n in list(map(int,sys.argv[1:])) or [51,52,53]:audit(n)
