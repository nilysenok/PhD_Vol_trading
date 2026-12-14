"""Independent K150–152 DVCA stream. Real run requires --calendar-approved.
Imports perform no event/price reads. Synthetic tests need no approval flag.
"""
from pathlib import Path
from functools import lru_cache
import importlib.util
import math
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked135',Path(__file__).with_name('krugi135_137.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev,lead,ROOT,DATA,inputs=old.prev,old.lead,old.ROOT,old.DATA,old.inputs
RULES={n:('W50','W75','W100') for n in (147,148,149)}
WEIGHTS={'W50':.5,'W75':.75,'W100':1.}
FIXED={(1,d) for d in range(1,9)}|{(2,23),(3,8),(5,1),(5,9),(6,12),(11,4)}
APPROVED=False
RMSE_ROWS=[]


def boolean(value):
    return str(value).strip().lower() in ('true','1','yes')


def normalize(raw):
    p=raw.copy()
    p['published']=pd.to_datetime(p.publication_at_msk)
    p['known']=pd.to_datetime(p.known_from_date_conservative)
    assert p.known.eq(p.published.dt.normalize()+pd.Timedelta(days=1)).all()
    assert not p.duplicated(['news_id','isin']).any()
    p['record']=pd.to_datetime(p.record_date,errors='coerce')
    p['amount']=pd.to_numeric(p.dps.astype(str).str.replace(',','.',regex=False),errors='coerce')
    p['cancelled']=p.is_ca_cancelled_by_this_notice.map(boolean)
    # Interpret the independently reviewed underlying-CA flag, not formal function.
    # This includes the documented revival87064 after mistaken cancellation87060.
    signatures=['record_date','dps','currency','is_ca_cancelled_by_this_notice','security_code','fraction_denominator_raw']
    for key,g in p.groupby(['isin','ca_reference','published'],dropna=False):
        assert len(g[signatures].drop_duplicates())==1,('Conflicting timestamp',key)
    p=p.sort_values(['isin','ca_reference','published','news_id'],kind='stable')
    p=p.drop_duplicates(['isin','ca_reference','published'],keep='last')
    assert p.ca_reference.astype(str).str.len().gt(0).all()
    p['stop']=p.groupby(['isin','ca_reference']).known.shift(-1).fillna(pd.Timestamp('2200-01-01'))
    multiplier=np.where(p.ticker.eq('VTBR')&p.published.lt('2024-07-15'),5000.,1.)
    p['amount']=p.amount*multiplier
    primary=~p.security_code.astype(str).str.endswith('/DR')&p.fraction_denominator_raw.astype(str).eq('')
    valid=(~p.cancelled)&p.currency.eq('RUB')&p.record.notna()&p.amount.gt(0)&np.isfinite(p.amount)&primary
    active=p.loc[valid&p.known.lt(p.stop)].copy()
    # Equal-valued, same-record distinct actions must not overlap without review.
    for key,g in active.groupby(['isin','record','amount']):
        records=list(g.itertuples())
        for i,left in enumerate(records):
            for right in records[i+1:]:
                if left.ca_reference!=right.ca_reference:
                    assert not (max(left.known,right.known)<min(left.stop,right.stop)),('Overlapping equal actions',key,left.news_id,right.news_id)
    return active


@lru_cache(None)
def events(period):
    assert APPROVED,'Calendar approval required before reading real data'
    endyear={'full':2025,'T2019':2019,'extended':2025}[period]
    paths=[ROOT/'proverka/region_DVCA_2016_2021.csv']+[ROOT/f'proverka/region_DVCA_{year}_{year}.csv' for year in range(2022,2026)]
    frames=[pd.read_csv(path,dtype=str,keep_default_na=False) for path in paths]
    raw=pd.concat(frames,ignore_index=True)
    assert set(raw.year.astype(int))==set(range(2016,2026))
    raw=raw.loc[raw.year.astype(int).le(endyear)].copy()
    return normalize(raw)


def working(day,fixed):
    return day.dayofweek<5 and (not fixed or (day.month,day.day) not in FIXED)


def back(day,fixed):
    day=pd.Timestamp(day)
    while not working(day,fixed):day-=pd.Timedelta(days=1)
    return day


def shift(day,n,fixed):
    step=1 if n>=0 else -1;remaining=abs(n)
    while remaining:
        day+=pd.Timedelta(days=step)
        if working(day,fixed):remaining-=1
    return day


def target(dates,h,fixed):
    unique=pd.DatetimeIndex(dates).unique()
    known={day:shift(back(day,fixed),h,fixed) for day in unique}
    return pd.Series(pd.DatetimeIndex(dates).map(known))


def prior_prices(rows,prices):
    value=np.full(len(rows),np.nan);observed=np.full(len(rows),np.datetime64('NaT'),dtype='datetime64[ns]')
    for ticker,ix in rows.groupby('ticker').indices.items():
        raw=prices.loc[prices.ticker.eq(ticker)&prices.close.gt(0)&np.isfinite(prices.close)].sort_values('date')
        assert not raw.date.duplicated().any()
        pos=raw.date.searchsorted(rows.iloc[ix].date,side='left')-1;valid=pos>=0
        value[np.asarray(ix)[valid]]=raw.close.to_numpy()[pos[valid]]
        observed[np.asarray(ix)[valid]]=raw.date.to_numpy()[pos[valid]]
    return value,observed


def addition(rows,h,versions,prices,n):
    combinations={147:[(False,False)],148:[(True,True)],149:[(False,False),(False,True),(True,False),(True,True)]}[n]
    price,observed=prior_prices(rows,prices);bank=[]
    legacy=rows.date.lt('2023-07-31').to_numpy()
    for fixedQ,fixedE in combinations:
        Q=target(rows.date,h,fixedQ).to_numpy();total=np.zeros(len(rows))
        for ev in versions.itertuples():
            eligible=rows.ticker.eq(ev.ticker)&rows.date.ge(ev.known)&rows.date.lt(ev.stop)&rows.date.le(ev.record)
            if not eligible.any():continue
            late=back(ev.record,fixedE);early=shift(late,-1,fixedE)
            hit=eligible.to_numpy()&((legacy&(Q==early.to_datetime64()))|(~legacy&(Q==late.to_datetime64())))
            total[hit]+=ev.amount
        y=np.zeros(len(rows));hit=total>0;y[hit]=total[hit]/price[hit]
        assert np.isfinite(y).all() and (y>=0).all() and (y<1).all(),'Invalid yield; stop before metrics'
        assert np.all(observed[hit]<rows.date.to_numpy()[hit])
        bank.append(y*y)
    return np.mean(bank,axis=0)


def forecasts(rows,h,n,source_events,prices):
    reference=lead.status.forecast(rows,h,44,source_events,prices)
    p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=reference.H44_W75
    period=rows.period_tag.iloc[0];source=old.support(period,h)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    p[['M','L']]=source[['M','L']].to_numpy();p['J']=addition(p,h,events(period),prices,n)
    out={}
    for rule in RULES[n]:
        frame=p.copy();frame[f'H{n}_{rule}']=p.M*p.L+WEIGHTS[rule]*p.J;out[rule]=frame
    return out


def rmse_comparison(n):
    doc=ROOT/f'krug_{n}'
    table=pd.read_csv(doc/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    prior=pd.read_csv(ROOT/'krug_108/RMSE_MAE.csv').set_index(['h','period','pravilo'])
    for period in ('full','T2019','extended'):
        baseline={}
        references={}
        for N in (5,22,63):
            name=f'H108_N{N}';p=pd.read_parquet(DATA/f'krug_108/{name}_{period}_h1.parquet')
            for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                value=float(np.sqrt(np.mean((g[name]-g.rv)**2)))
                np.testing.assert_allclose(value,prior.loc[(1,label,name),'rmse'],rtol=1e-12,atol=1e-14)
                baseline[label,name]=value
                if n==147:RMSE_ROWS.append(dict(period=label,model=name,rmse=value))
            references[name]=p[['ticker','date','tp','rv']]
        for rule in RULES[n]:
            name=f'H{n}_{rule}';p=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h1.parquet')
            for ref in references.values():pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],ref,check_exact=True)
            for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                value=float(np.sqrt(np.mean((g[name]-g.rv)**2)))
                np.testing.assert_allclose(value,table.loc[(1,label,name),'rmse'],rtol=1e-12,atol=1e-14)
                row=dict(period=label,model=name,rmse=value)
                row.update({f'delta_vs_H108_N{N}':value-baseline[label,f'H108_N{N}'] for N in (5,22,63)})
                RMSE_ROWS.append(row)
    print(n,'h1 RMSE compared with all3 original108 rows on identical keys PASS',flush=True)


def audit(n):
    events,prices=inputs();root=ROOT/f'krug_{n}';data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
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
                for col in (name,'baseline','baseline_reference','M','L','J'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                assert cover.loc[(h,period,name),'n'] == len(p)
                assert cover.loc[(h,period,name),'changed']==saved[name].ne(saved.baseline_reference).sum()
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


def benchmark_tables(n, rule):
    """Independent pairwise DM and multiplicity checks using already verified forecast files."""
    name = f'H{n}_{rule}'
    doc, data = ROOT/f'krug_{n}', DATA/f'krug_{n}'
    table = pd.read_csv(doc/'DM_BENCHMARKS.csv'); table = table.loc[table.pravilo.eq(name)].set_index(['h', 'period', 'benchmark'])
    coverage = pd.read_csv(doc/'COVERAGE.csv').set_index(['h', 'period', 'pravilo'])
    events, prices = inputs()
    pvalues = {}
    for period in ('full', 'T2019', 'extended'):
        for h in (1, 5, 22):
            saved = pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
            p = prev.source(period, h)
            np.testing.assert_array_equal(saved[['ticker', 'date', 'tp']].to_numpy(), p[['ticker', 'date', 'tp']].to_numpy())
            reference = lead.status.forecast(p, h, 44, events, prices).H44_W75
            row = coverage.loc[(h, period, name)]
            assert row['n'] == len(p)
            assert row['changed'] == int(saved[name].ne(reference).sum())
            if period != 'full':
                continue
            panel = pd.read_parquet(DATA/f'panel/PANEL_full_h{h}.parquet', columns=['ticker', 'date', 'f_harj', 'f_xgb'])
            # h5's closed component is scored by mean seed losses, not QLIKE(mean forecast).
            suffix = '22k1' if h == 22 else str(h)
            loss_path = DATA.parents[2].parent/f'PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_POTERI_full_h{suffix}.parquet'
            losses = pd.read_parquet(loss_path, columns=['ticker', 'date', 'loss']).rename(columns={'loss': 'lgbm_loss'})
            if h == 5:
                seeds = pd.read_parquet(loss_path.with_name('LGBM_NH_ZERNA_full_h5.parquet'))
                seeds = seeds.loc[seeds.rv.gt(0)].copy()
                assert set(seeds.seed.unique()) == {42, 43, 44}
                ratio = seeds.rv/seeds.f
                seeds['independent_seed_loss'] = ratio-1-np.log(ratio)
                grouped = seeds.groupby(['ticker', 'date']).agg(independent_seed_loss=('independent_seed_loss', 'mean'), seed_count=('seed', 'size')).reset_index()
                assert grouped.seed_count.eq(3).all()
                paired = losses.merge(grouped, on=['ticker', 'date'], validate='one_to_one')
                np.testing.assert_allclose(paired.lgbm_loss, paired.independent_seed_loss, rtol=2e-12, atol=2e-13)
            panel = panel.merge(losses, on=['ticker', 'date'], validate='one_to_one')
            aligned = saved[['ticker', 'date', 'rv', name]].merge(panel, on=['ticker', 'date'], validate='one_to_one')
            for label, frame in [('full', aligned), ('full_bez2022', aligned.loc[aligned.date.dt.year.ne(2022)])]:
                for model in ('harj', 'xgb', 'lgbm'):
                    payload = frame.copy()
                    ratio = payload.rv/payload[name]
                    hybrid_loss = ratio-1-np.log(ratio)
                    if model == 'lgbm':
                        component_loss = payload.lgbm_loss
                    else:
                        ratio = payload.rv/payload[f'f_{model}']
                        component_loss = ratio-1-np.log(ratio)
                    d = (component_loss-hybrid_loss)/(17*payload.groupby('ticker').rv.transform('size'))
                    daily = d.groupby(payload.date).sum().to_numpy()
                    number = len(daily)
                    lag = max(h-1, int(4*(number/100)**(2/9)))
                    center = daily-daily.mean()
                    covariance = [np.dot(center[k:], center[:number-k])/number for k in range(lag+1)]
                    variance = covariance[0]+2*sum((1-k/(lag+1))*covariance[k] for k in range(1, lag+1))
                    statistic = daily.mean()/math.sqrt(variance/number)
                    pvalue = math.erfc(abs(statistic)/math.sqrt(2))
                    key = h, label, model
                    np.testing.assert_allclose(pvalue, table.loc[key, 'p2'], rtol=2e-8, atol=2e-13, err_msg=str(key))
                    np.testing.assert_allclose(statistic, table.loc[key, 'dm'], rtol=2e-8, atol=2e-12)
                    assert number == table.loc[key, 'T'] and lag == table.loc[key, 'lag']
                    pvalues[key] = pvalue
    for period in ('full', 'full_bez2022'):
        keys = [(h, period, model) for h in (1, 5, 22) for model in ('harj', 'xgb', 'lgbm')]
        np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in keys]), [table.loc[k, 'p2_holm9'] for k in keys], rtol=2e-8, atol=2e-13)
        harj = [(h, period, 'harj') for h in (1, 5, 22)]
        np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in harj]), [table.loc[k, 'p2_holm3_harj'] for k in harj], rtol=2e-8, atol=2e-13)
    print(n, 'coverage n/changed and pairwise DM/Holm9/Holm3 against closed three PASS', flush=True)



if __name__=='__main__':
    import sys
    APPROVED='--calendar-approved' in sys.argv
    assert APPROVED,'Explicit calendar approval required'
    for n in [int(v) for v in sys.argv[1:] if not v.startswith('--')] or [147,148,149]:
        audit(n)
        rmse_comparison(n)
        for rule in RULES[n]:benchmark_tables(n, rule)

    pd.DataFrame(RMSE_ROWS).to_csv(ROOT/'proverka/RMSE_147_149_VS108.csv',index=False)
