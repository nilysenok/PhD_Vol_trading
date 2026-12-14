"""Independent evaluation and early-selection audit123–128."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('state_audit',Path(__file__).with_name('krugi123_128_core.py'))
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
ROOT=core.ROOT;prev=core.prev;lead=core.lead


@lru_cache(None)
def layers(period,h):
    p=prev.source(period,h).assign(period_tag=period);events,prices=core.div.inputs();parts=[]
    for n in (87,88,89):
        for rule,frame in core.div.forecasts(p,h,n,events,prices).items():parts.append(frame.D.to_numpy())
    return core.bars.support(period,h),core.div.risk(period,h),np.mean(parts,axis=0)


def replacement(S,F,V,D):
    ratio=np.sqrt(np.clip(np.asarray(S)/np.asarray(F),.25,4))
    ratio=np.where(np.isnan(ratio),1.,ratio)
    return (np.asarray(D)+np.asarray(V)*ratio)/(np.asarray(D)+np.asarray(V))


def audit(n):
    frozen=core.selection(n);name=f'H{n}_V';root=ROOT/f'krug_{n}';data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
    rez=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo']);dm=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo'])
    err=pd.read_csv(root/'RMSE_MAE.csv').set_index(['h','period','pravilo']);cover=pd.read_csv(root/'COVERAGE.csv').set_index(['h','period','pravilo'])
    annual=pd.read_csv(root/'PO_GODAM.csv').set_index(['h','period','pravilo','year']);papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['h','period','pravilo','ticker'])
    events,prices=core.div.inputs();maximum=0.;checked=0;pvalues={}
    for period,end in core.bars.ENDS.items():
        tag='T2019' if period=='T2019' else 'full'
        for h in (1,5,22):
            raw=prev.source(period,h);prior=lead.status.forecast(raw,h,44,events,prices)
            p=raw.copy();p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=prior.H44_W75
            feature=raw[['ticker','date']].merge(core.frame(end,n),on=['ticker','date'],how='left',validate='one_to_one')
            model=frozen[tag]['models'][str(h)];assert pd.Timestamp(model['last_tp'])<p.date.min()
            S=core.signal(feature,model);S[~np.isfinite(feature[core.BASE]).all(axis=1)]=np.nan
            P,V,D=layers(period,h);M=replacement(S,p.baseline.to_numpy(),V,D);p['P']=P;p['V']=V;p['D']=D;p['S']=S;p['M']=M;p[name]=P*M
            saved=pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
            pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],saved[['ticker','date','tp','rv']],check_exact=True)
            for col in ('baseline','baseline_reference','P','V','D','S','M',name):
                np.testing.assert_allclose(p[col],saved[col],rtol=3e-11,atol=2e-14,equal_nan=True)
                maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
            assert cover.loc[(h,period,name),'n']==len(p)
            assert cover.loc[(h,period,name),'changed']==saved[name].ne(saved.baseline_reference).sum()
            for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                key=(h,label,name);value=prev.a.old.qlike(g,name)
                np.testing.assert_allclose(value,rez.loc[key,'m17'],rtol=3e-11,atol=2e-14)
                np.testing.assert_allclose(value-prev.a.old.qlike(g,'baseline_reference'),rez.loc[key,'delta_vs_H44_W75'],rtol=3e-10,atol=2e-14)
                pvalues[key]=prev.a.old.pvalue(g,name,h)
                np.testing.assert_allclose(pvalues[key],dm.loc[key,'p2'],rtol=3e-9,atol=2e-14)
                np.testing.assert_allclose([np.sqrt(np.mean((g[name]-g.rv)**2)),np.mean(abs(g[name]-g.rv))],err.loc[key,['rmse','mae']],rtol=3e-11,atol=2e-14)
            for t,g in p.groupby('ticker'):np.testing.assert_allclose(prev.a.old.qlike(g,name),papers.loc[(h,period,name,t),'qlike'],rtol=3e-11,atol=2e-14)
            for y,g in p.groupby(p.date.dt.year):np.testing.assert_allclose(prev.a.old.qlike(g,name),annual.loc[(h,period,name,y),'m17'],rtol=3e-11,atol=2e-14)
    for periods,col in [(['full'],'p2_holm3'),(['extended'],'p2_holm3'),(['full','T2019','full_bez2022'],'p2_holm9')]:
        keys=[(h,p,name) for p in periods for h in (1,5,22)]
        np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in keys]),[dm.loc[k,col] for k in keys],rtol=3e-9,atol=2e-14)
    pop=pd.read_csv(root/f'POPYTKI_k{n}.csv');opened=pd.read_csv(root/f'OTKRYTIYA_k{n}.csv');assert len(pop)==30 and len(opened)==6
    registry(n)
    print(n,checked,'forecast/input/layer comparisons;maxdiff',maximum,'QLIKE/DM/Holm/metrics/registry PASS',flush=True)


def registry(n):
    frozen=core.json.loads((ROOT/f'krug_{n}/SELECTION.json').read_text())
    card='K126_128_krugi123_125.md' if n<126 else 'K129_131_krugi126_128.md'
    assert frozen['card_sha256']==core.hashlib.sha256((ROOT/'kartochki'/card).read_bytes()).hexdigest()
    root=ROOT/f'krug_{n}';pop=pd.read_csv(root/f'POPYTKI_k{n}.csv');opened=pd.read_csv(root/f'OTKRYTIYA_k{n}.csv');table=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo'])
    for r in pop.itertuples():
        if r.period.startswith('val'):
            tag='full' if r.period=='val2016' else 'T2019';rule=r.pravilo.split('_',1)[1]
            expected=next(v['m17'] for v in frozen[tag]['validation'] if v['h']==r.gorizont and v['spec']==rule)
        else:expected=table.loc[(r.gorizont,r.period,r.pravilo),'m17']
        np.testing.assert_allclose(r.m17,expected,rtol=1e-12,atol=1e-14)
    columns=['gorizont','period','pravilo']
    pd.testing.assert_frame_equal(opened[columns].reset_index(drop=True),pop.loc[pop.period.isin(['full','T2019']),columns].reset_index(drop=True),check_dtype=False)
    print(n,'card hash and 30 attempts/6 openings matched by rule,horizon,period,value PASS')


if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or range(123,129):audit(n)
