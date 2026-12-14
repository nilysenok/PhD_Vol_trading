"""Independent K123–125: stock candle levels and strictly past daily calibration."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import datetime as dt
import math
import numpy as np
import pandas as pd
spec = importlib.util.spec_from_file_location('checked108', Path(__file__).with_name('krugi108_110.py'))
old = importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
spec = importlib.util.spec_from_file_location('checked111', Path(__file__).with_name('krugi111_113.py'))
stocks = importlib.util.module_from_spec(spec);spec.loader.exec_module(stocks)
prev, lead, ROOT, DATA, inputs = old.prev, old.lead, old.ROOT, old.DATA, old.inputs
RULES = {n: ('N22', 'N63', 'N126') for n in (120, 121, 122)}
ENDS = old.ENDS


def daily(raw, n):
    p = raw[['timestamp', 'open', 'high', 'low', 'close']].copy()
    p['timestamp'] = pd.to_datetime(p.timestamp)
    assert not p.timestamp.duplicated().any(), 'Duplicate ticker/timestamp'
    p = p.loc[p.timestamp.dt.time.ge(dt.time(10)) & p.timestamp.dt.time.le(dt.time(18,20))].sort_values('timestamp')
    prices = p[['open', 'high', 'low', 'close']].to_numpy()
    assert np.isfinite(prices).all() and (prices > 0).all(), 'Bad OHLC'
    assert p.high.ge(p.low).all(), 'High below low'
    r = np.log(p.close/p.open)
    width = np.log(p.high/p.low)
    if n == 120:
        measure = r*r
    elif n == 121:
        measure = (width/(2*np.sqrt(np.log(2))))**2
    else:
        measure = width**2/2 - (2*np.log(2)-1)*r**2
    p['J'] = measure
    g = p.groupby(p.timestamp.dt.normalize()).J.agg(['sum', 'count'])
    return g['sum'].where(g['count'].ge(24) & g['sum'].gt(0)).dropna()


@lru_cache(None)
def indicators(period, n):
    out = {}
    end = pd.Timestamp(ENDS[period])+pd.Timedelta(days=1)
    for ticker in stocks.TICKERS:
        path = stocks.DIR/f'{ticker}.parquet'
        raw = pd.read_parquet(path, columns=['timestamp','open','high','low','close'], filters=[
            ('timestamp','>=',pd.Timestamp('2014-01-01')), ('timestamp','<',end)])
        assert raw.timestamp.lt(end).all() and raw.timestamp.ge('2014-01-01').all()
        out[ticker] = daily(raw, n)
    return out


def level(history, rv, h, window):
    """All J dates, including current for U; only preceding dates for C."""
    history = history.sort_index()
    assert history.gt(0).all() and np.isfinite(history).all()
    rv = rv.reindex(history.index)
    values, actual = history.to_numpy(), rv.to_numpy()
    widths = {1:(1,5,22), 5:(5,22,63), 22:(22,63,126)}[h]
    result = np.full(len(history), np.nan)
    for k in range(len(history)):
        if k < window or k+1 < max(widths):
            continue
        past = actual[k-window:k]
        if not (np.isfinite(past).all() and (past >= 0).all()):
            continue
        C = float(past.sum()/values[k-window:k].sum())
        if C <= 0:
            continue
        U = np.mean([values[k-width+1:k+1].mean() for width in widths])
        result[k] = U*C
    return pd.Series(result, index=history.index)


@lru_cache(None)
def scales(period, n, h, window):
    raw = stocks.states.source(ENDS[period])
    rv = raw.set_index(['ticker','date']).rv
    return {ticker:level(history, rv.loc[ticker], h, window)
            for ticker,history in indicators(period,n).items()}


def multiplier(levels, baseline, D, V):
    clipped = np.clip(levels, baseline/4, baseline*4)
    m = (D+V*np.sqrt(clipped/baseline))/(D+V)
    return np.where(np.isfinite(levels), m, 1.)


@lru_cache(None)
def support(period,h):
    source = old.support(period,h).copy()
    additions = []
    for n,rules in {87:('FF','FB','PF'),88:('SOON','LATE','RAMP'),89:('CAP','ROOT','CROSS')}.items():
        for rule in rules:
            name=f'H{n}_{rule}'
            saved=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet', columns=['ticker','date','tp','rv','D','V'])
            pd.testing.assert_frame_equal(source[['ticker','date','tp','rv']], saved[['ticker','date','tp','rv']], check_exact=True)
            additions.append(saved.D.to_numpy())
            if n==87 and rule=='FF':V=saved.V.to_numpy()
    source['D']=np.mean(additions,axis=0);source['V']=V
    return source


def forecasts(rows,h,n,events,prices):
    baseline=lead.status.forecast(rows,h,44,events,prices)
    p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=baseline.H44_W75
    period=rows.period_tag.iloc[0];source=support(period,h)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    p[['P','D','V']]=source[['P','D','V']].to_numpy();out={}
    for rule in RULES[n]:
        estimates=scales(period,n,h,int(rule[1:]));values=np.full(len(p),np.nan)
        for ticker,positions in p.groupby('ticker').indices.items():
            values[positions]=estimates[ticker].reindex(p.loc[positions,'date']).to_numpy()
        frame=p.copy();frame['M']=multiplier(values,p.baseline.to_numpy(),p.D.to_numpy(),p.V.to_numpy())
        frame[f'H{n}_{rule}']=p.P*frame.M;out[rule]=frame
    return out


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
                for col in (name,'baseline','baseline_reference','P','D','V','M'):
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
    for n in list(map(int,sys.argv[1:])) or [120,121,122]:
        audit(n)
        for rule in RULES[n]:benchmark_tables(n, rule)
