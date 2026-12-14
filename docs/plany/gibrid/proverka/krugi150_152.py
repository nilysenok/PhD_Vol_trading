"""Independent K153–155 paper weights and state hierarchies."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import math
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked135',Path(__file__).with_name('krugi135_137.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
spec=importlib.util.spec_from_file_location('checked141',Path(__file__).with_name('krugi141_143.py'))
activity=importlib.util.module_from_spec(spec);spec.loader.exec_module(activity)
prev,lead,ROOT,DATA,inputs=old.prev,old.lead,old.ROOT,old.DATA,old.inputs
RULES={n:('P5','P22','P63') for n in (150,151,152)}
RMSE_ROWS=[]


def prefix(values):
    return np.concatenate([np.zeros((1,)+values.shape[1:]),np.cumsum(values,axis=0)])


def adjustments(history,query,n,k):
    H=history.copy();Q=query.copy()
    error=(H.rv/(H.M*H.L+H.D)).to_numpy();e=np.clip(error,.125,8.)
    slope=(H.M*(H.K-H.L)/(H.M*H.L+H.D)).to_numpy()
    g=np.clip(error-1,-1,7)*slope;curvature=slope*slope
    order=np.argsort(H.tp.to_numpy(),kind='stable');dates=H.tp.to_numpy()[order]
    all_g=prefix(g[order]);all_H=prefix(curvature[order]);all_e=prefix(e[order])
    all_counts=np.arange(len(H)+1)
    all_state_count=np.column_stack([prefix((H.state.to_numpy()[order]==s).astype(float)) for s in range(8)])
    all_state_e=np.column_stack([prefix(e[order]*(H.state.to_numpy()[order]==s)) for s in range(8)])
    global_pos=np.searchsorted(dates,Q.date.to_numpy(),side='left')
    W=np.clip(all_g[global_pos]/(17+all_H[global_pos]),0,1)
    G=(170+all_e[global_pos])/(170+all_counts[global_pos])
    weights=np.zeros(len(Q));factor=np.ones(len(Q))
    for ticker,rows in Q.groupby('ticker').indices.items():
        indices=np.flatnonzero(H.ticker.to_numpy()==ticker)
        indices=indices[np.argsort(H.tp.to_numpy()[indices],kind='stable')]
        count=np.searchsorted(H.tp.to_numpy()[indices],Q.iloc[rows].date.to_numpy(),side='left')
        local_e=prefix(e[indices]);local_g=prefix(g[indices]);local_H=prefix(curvature[indices])
        weights[rows]=np.clip((local_g[count]+k*W[rows])/(local_H[count]+k),0,1)
        current_state=Q.iloc[rows].state.to_numpy(dtype=int)
        historical_state=H.state.to_numpy()[indices]
        if n==151:
            mean=(k+local_e[count])/(k+count)
            logs=np.zeros(len(rows));number=np.zeros(len(rows))
            for bit in (1,2,4):
                active=(current_state&bit)>0;past=(historical_state&bit)>0
                total=prefix(e[indices]*past);frequency=prefix(past.astype(float))
                relative=(k*mean+total[count])/(k+frequency[count])/mean
                logs+=active*np.log(relative);number+=active
            active=number>0
            factor[np.asarray(rows)[active]]=np.exp(logs[active]/number[active])
            weights[rows]=0.
        elif n==152:
            pos=global_pos[rows]
            Gs=(17*G[rows]+all_state_e[pos,current_state])/(17+all_state_count[pos,current_state])
            Ui=(k*G[rows]+local_e[count])/(k+count)
            local_state_count=np.column_stack([prefix((historical_state==s).astype(float)) for s in range(8)])
            local_state_e=np.column_stack([prefix(e[indices]*(historical_state==s)) for s in range(8)])
            B=(k*Ui*Gs/G[rows]+local_state_e[count,current_state])/(k+local_state_count[count,current_state])
            factor[rows]=np.sqrt(B)
    return weights,factor


@lru_cache(None)
def support(period,h):
    p=old.support(period,h).copy();J=[]
    for n in (147,148,149):
        f=pd.read_parquet(DATA/f'krug_{n}/H{n}_W75_{period}_h{h}.parquet',columns=['ticker','date','tp','rv','J'])
        pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],f[['ticker','date','tp','rv']],check_exact=True)
        J.append(f.J.to_numpy())
    p['D']=.75*np.mean(J,axis=0)
    raw=activity.bars.states.source(activity.ENDS[period])
    x=activity.bars.states.design(raw,p[['ticker','date']])
    jump=(x.jump_share.ge(.5)&x.observed.lt(x.date)).to_numpy()
    z=activity.centered(activity.indicators(period)[141],22)
    turnover=z.reindex(pd.MultiIndex.from_frame(p[['ticker','date']])).fillna(0.).ge(np.log(2)).to_numpy()
    p['state']=jump.astype(int)+2*turnover.astype(int)+4*p.D.gt(0).to_numpy().astype(int)
    return p


def forecasts(rows,h,n,events,prices):
    reference=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=reference.H44_W75
    period=rows.period_tag.iloc[0];source=support(period,h)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    p[['M','L','D','state']]=source[['M','L','D','state']].to_numpy();out={}
    for rule in RULES[n]:
        value=p.copy();value['w'],value['C']=adjustments(source,source,n,int(rule[1:]))
        mixed=p.M*((1-value.w)*p.L+value.w*source.K)+p.D
        value[f'H{n}_{rule}']=mixed*value.C;out[rule]=value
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
                if n==150:RMSE_ROWS.append(dict(period=label,model=name,rmse=value))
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
                for col in (name,'baseline','baseline_reference','M','D','L','state','w','C'):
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
    for n in list(map(int,sys.argv[1:])) or [150,151,152]:
        audit(n)
        rmse_comparison(n)
        for rule in RULES[n]:benchmark_tables(n, rule)

    pd.DataFrame(RMSE_ROWS).to_csv(ROOT/'proverka/RMSE_150_152_VS108.csv',index=False)
