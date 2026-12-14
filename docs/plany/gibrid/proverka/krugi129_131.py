"""Independent K132–134: target-date relative robust QLIKE fitting."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import json
import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def load(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


core=load('krugi123_128_core');prior=load('krugi120_122')
prev,lead,ROOT,DATA,inputs=prior.prev,prior.lead,prior.ROOT,prior.DATA,prior.inputs
BASE=core.BASE;OPTIONS=core.OPTIONS
RULES={n:('V',) for n in (129,130,131)}
EXTRA=OPTIONS['C']
DIAGNOSTICS=[]


def bounded_targets(frame):
    p=frame[['ticker','tp','y','B']].copy()
    assert not p.duplicated(['ticker','tp']).any()
    ratio=p.y/p.B
    by=ratio.groupby(p.tp)
    median=by.transform('median')
    count=p.ticker.groupby(p.tp).transform('nunique')
    reference=np.where((count>=12)&(median>=1),median,1.)
    return np.minimum(p.y.to_numpy(),8*p.B.to_numpy()*reference)


def design(frame,columns,mean=None,scale=None):
    raw=frame[columns].fillna(0).to_numpy()
    if mean is None:
        mean=raw.mean(axis=0);scale=raw.std(axis=0);scale[scale<1e-10]=1.
    x=np.column_stack([np.ones(len(raw)),np.clip((raw-mean)/scale,-5,5)])
    return x,np.asarray(mean),np.asarray(scale)


def fit(frame,extra):
    columns=BASE+extra;x,mean,scale=design(frame,columns)
    ratio=bounded_targets(frame)/frame.B.to_numpy()
    penalty=np.r_[0.,np.full(x.shape[1]-1,.02)]
    def evaluate(beta):
        z=np.einsum("ij,j->i",x,beta);w=ratio*np.exp(-z)
        objective=np.mean(w+z)+.5*np.dot(penalty,beta*beta)
        gradient=np.einsum("ij,i->j",x,1-w)/len(x)+penalty*beta
        hessian=np.einsum("ij,ik,i->jk",x,x,w)/len(x)+np.diag(penalty)
        return objective,gradient,hessian
    opt=minimize(lambda b:evaluate(b)[:2],np.zeros(x.shape[1]),method='BFGS',jac=True,
                 options={'gtol':1e-9,'maxiter':1000})
    beta=opt.x.copy()
    for _ in range(8):
        objective,gradient,hessian=evaluate(beta)
        if abs(gradient).max()<1e-10:break
        candidate=beta-np.linalg.solve(hessian,gradient)
        if evaluate(candidate)[0]>objective+1e-12:break
        beta=candidate
    objective,gradient,_=evaluate(beta)
    assert abs(gradient).max()<1e-7
    return dict(columns=columns,mean=mean,scale=scale,beta=beta,count=len(frame),
                last_tp=frame.tp.max(),objective=objective,grad=abs(gradient).max())


def verify(frame,extra,stored):
    own=fit(frame,extra)
    for key in ('mean','scale'):np.testing.assert_allclose(own[key],stored[key],rtol=2e-12,atol=2e-13)
    assert own['columns']==stored['columns'] and own['count']==stored['count']
    assert str(own['last_tp'].date())==stored['last_tp']
    np.testing.assert_allclose(own['beta'],stored['beta'],rtol=2e-6,atol=2e-7)
    x,_,_=design(frame,stored['columns'],np.asarray(stored['mean']),np.asarray(stored['scale']))
    beta=np.asarray(stored['beta']);ratio=bounded_targets(frame)/frame.B.to_numpy()
    gradient=np.einsum("ij,i->j",x,1-ratio*np.exp(-np.einsum("ij,j->i",x,beta)))/len(x)+np.r_[0.,.02*beta[1:]]
    assert abs(gradient).max()<2e-9,abs(gradient).max()
    DIAGNOSTICS.append({'count':len(frame),'last_tp':str(own['last_tp'].date()),
        'stored_gradient_max':float(abs(gradient).max()),
        'independent_beta_delta_max':float(abs(own['beta']-beta).max())})
    return own


@lru_cache(None)
def selection(n):
    frozen=json.loads((ROOT/f'krug_{n}/SELECTION.json').read_text());maximum=0.
    for period in ('full','T2019'):
        s=frozen[period];year=2016 if period=='full' else 2018
        totals=dict.fromkeys(OPTIONS,0.);fitted={};frames={}
        for h in (1,5,22):
            p=core.training(f'{year}-12-31',h,n);frames[h]=p
            tr=p.loc[p.tp.dt.year.lt(year)]
            va=p.loc[p.tp.dt.year.eq(year)&p.date.dt.year.eq(year)]
            assert tr.tp.max()<va.date.min()
            for k,extra in OPTIONS.items():
                record=next(v for v in s['validation'] if v['h']==h and v['spec']==k)
                own=verify(tr,extra,record['train']);fitted[h,k]=own
                ratio=va.y/core.signal(va,own)
                value=float((ratio-1-np.log(ratio)).groupby(va.ticker).mean().mean())
                assert record['n']==len(va)
                np.testing.assert_allclose(value,record['m17'],rtol=2e-6,atol=2e-7)
                totals[k]+=value;maximum=max(maximum,abs(value-record['m17']))
        chosen=next(k for k in OPTIONS if totals[k]<=min(totals.values())+1e-10)
        assert chosen==s['chosen'],(n,period,chosen,s['chosen'])
        for h in (1,5,22):
            if period=='full':verify(frames[h],OPTIONS[chosen],s['models'][str(h)])
            else:
                stored=s['models'][str(h)]
                record=next(v for v in s['validation'] if v['h']==h and v['spec']==chosen)
                assert stored==record['train'],'T2019 must not be refitted'
    print(n,'selection/independent optimizer/stored gradient PASS; max validation delta',maximum,flush=True)
    return frozen


def forecasts(rows,h,n,events,prices):
    baseline=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=baseline.H44_W75
    period=rows.period_tag.iloc[0];source=prior.support(period,h)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    p[['P','D','V']]=source[['P','D','V']].to_numpy()
    end=prior.ENDS[period];grid=core.frame(end,n)
    x=p[['ticker','date']].merge(grid,on=['ticker','date'],how='left',validate='one_to_one')
    model=selection(n)['T2019' if period=='T2019' else 'full']['models'][str(h)]
    assert pd.Timestamp(model['last_tp'])<p.date.min()
    S=core.signal(x,model);S[~np.isfinite(x[BASE]).all(axis=1)]=np.nan
    p['S']=S;p[EXTRA]=x[EXTRA].fillna(0).to_numpy()
    p['M']=prior.multiplier(S,p.baseline.to_numpy(),p.D.to_numpy(),p.V.to_numpy())
    p[f'H{n}_V']=p.P*p.M
    return {'V':p}


def audit_registry(n):
    root=ROOT/f'krug_{n}';frozen=selection(n)
    pop=pd.read_csv(root/f'POPYTKI_k{n}.csv')
    opened=pd.read_csv(root/f'OTKRYTIYA_k{n}.csv')
    rez=pd.read_csv(root/'REZ.csv').rename(columns={'h':'gorizont'})
    assert len(pop)==30 and len(opened)==6
    keys=['gorizont','period','pravilo']
    assert not pop.duplicated(keys).any()
    early=pop.loc[pop.period.isin(['val2016','val2018'])]
    final=pop.loc[~pop.period.isin(['val2016','val2018'])]
    assert len(early)==18 and len(final)==12
    for period,year in [('full',2016),('T2019',2018)]:
        for record in frozen[period]['validation']:
            row=early.loc[early.period.eq(f'val{year}') & early.gorizont.eq(record['h']) & early.pravilo.eq(f"H{n}_{record['spec']}")]
            assert len(row)==1
            np.testing.assert_allclose(row.m17.iloc[0],record['m17'],rtol=2e-12,atol=2e-13)
    paired=final.merge(rez,on=keys,validate='one_to_one',suffixes=('_pop','_rez'))
    assert len(paired)==len(final)==len(rez)
    np.testing.assert_array_equal(paired.m17_pop,paired.m17_rez)
    expected=final.loc[final.period.isin(['full','T2019']),keys].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(opened[keys].sort_values(keys).reset_index(drop=True),expected)
    print(n,'30 attempts:18 early/12 final;6 opening rows PASS',flush=True)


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
                for col in (name,'baseline','baseline_reference','P','D','V','S','M'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                # Extra features audited through independently rebuilt train/validation
                # and frozen standardization; prediction files do not persist them.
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
    audit_registry(n)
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
    only='--selection-only' in sys.argv
    rounds=[int(x) for x in sys.argv[1:] if not x.startswith('--')] or [129,130,131]
    for n in rounds:
        selection(n)
        if not only:
            audit(n)
            for rule in RULES[n]:benchmark_tables(n, rule)

    (ROOT/'proverka/SELECTION_129_131_CHECK.json').write_text(json.dumps(DIAGNOSTICS,indent=2)+'\n')
