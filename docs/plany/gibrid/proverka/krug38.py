"""Independent K41 fixed HAR-J/LightGBM mixtures."""
from pathlib import Path
import hashlib
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit36',Path(__file__).with_name('krug36.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
old=a.old
DOC=Path('docs/plany/gibrid/krug_38');DATA=Path('data/regen/gl3v_gibrid/krug_38')
LG=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm')


def inputs(period,h):
    p=a.load(period,h)
    if period=='T2019':p=p.loc[p.rol.eq('test2019')&p.date.dt.year.eq(2019)].copy()
    name=f'LGBM_NH_{period}_h{h}.parquet'
    manifest={line.split()[1]:line.split()[0] for line in (LG/'docs/plany/lgbm/nh/ryady/SHA256SUMS.txt').read_text().splitlines() if len(line.split())==2}
    path=LG/'data/regen/gl3v_lgbm/nh/ryady'/name
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==manifest.get(name)
    lg=pd.read_parquet(path)
    if period=='T2019':lg=lg.loc[lg.rol.eq('test2019')&lg.date.dt.year.eq(2019)]
    lg=lg.loc[lg.rv.gt(0)].sort_values(['ticker','date']).reset_index(drop=True)
    p=p.sort_values(['ticker','date']).reset_index(drop=True)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],lg[['ticker','date','tp','rv']],check_dtype=False)
    return p.assign(A=(p.A+p.B)/2,B=lg.f)


def prediction(p,rule,control=False):
    p=p.reset_index(drop=True)
    sign=(p.A>p.B).astype(float);tail=(abs(np.log(p.A/p.B))>np.log(2)).astype(float)
    cell={'SIGN':sign,'TAIL':tail,'CROSS':2*sign+tail}[rule]
    if control:cell=cell.groupby(p.ticker).shift(250)
    base=(p.A+p.B)/2;multiplier=np.ones(len(p))
    dates=pd.DatetimeIndex(sorted(p.tp.unique()),name='tp')
    for value in sorted(cell.dropna().unique()):
        rows=pd.DataFrame({'tp':p.tp,'ratio':(p.rv/base).where(cell.eq(value))})
        history=rows.groupby('tp').ratio.agg(['sum','count']).reindex(dates,fill_value=0).rolling(252,min_periods=1).sum()
        past=old.past_table(p,history)
        eligible=cell.eq(value)&past['count'].ge(170)
        multiplier[eligible]=((past['sum']+170)/(past['count']+170))[eligible]
    return base.to_numpy()*multiplier


def audit():
    rez=pd.read_csv(DOC/'REZ.csv').set_index(['h','period','pravilo'])
    dm=pd.read_csv(DOC/'ZNACH.csv').set_index(['h','period','pravilo'])
    err=pd.read_csv(DOC/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    papers=pd.read_csv(DOC/'PO_BUMAGAM.csv').set_index(['h','period','pravilo','ticker'])
    annual=pd.read_csv(DOC/'PO_GODAM.csv').set_index(['h','period','pravilo','year'])
    control=pd.read_csv(DOC/'CONTROL_REZ.csv').set_index(['h','period','pravilo'])
    cdm=pd.read_csv(DOC/'CONTROL_ZNACH.csv').set_index(['h','period','pravilo'])
    diag=pd.read_csv(DOC/'DIAGNOSTIKA.csv').fillna('')
    deltas={}
    pvals={};checked=0
    for h in (1,5,22):
        for period in ('full','T2019'):
            p=inputs(period,h)
            for rule in ('SIGN','TAIL','CROSS'):
                f=prediction(p,rule)
                name='H38_'+rule;p[name]=f
                saved=pd.read_parquet(DATA/f'{name}_{period}_h{h}.parquet')
                np.testing.assert_allclose(f,saved[name],rtol=1e-12,atol=1e-14)
                p[name+'_k']=prediction(p,rule,True)
                np.testing.assert_allclose(p[name+'_k'],saved[name+'_k'],rtol=1e-12,atol=1e-14);checked+=2*len(p)
                for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                    key=(h,label,name)
                    qcontrol=old.qlike(g,name+'_k')
                    np.testing.assert_allclose(old.pvalue(g,name+'_k',h),cdm.loc[(h,label,name+'_k'),'p2'],rtol=1e-10,atol=1e-14)
                    np.testing.assert_allclose(qcontrol,control.loc[(h,label,name+'_k'),'m17'],rtol=1e-12,atol=1e-14)
                    baseline=old.qlike(g.assign(base=(g.A+g.B)/2),'base')
                    deltas[h,label,name]=(old.qlike(g,name)-baseline,qcontrol-baseline)
                    np.testing.assert_allclose(old.qlike(g,name),rez.loc[key,'m17'],rtol=1e-12,atol=1e-14)
                    pvals[key]=old.pvalue(g,name,h)
                    np.testing.assert_allclose(pvals[key],dm.loc[key,'p2'],rtol=1e-10,atol=1e-14)
                    np.testing.assert_allclose([np.sqrt(np.mean((g[name]-g.rv)**2)),np.mean(abs(g[name]-g.rv))],err.loc[key,['rmse','mae']],rtol=1e-12,atol=1e-14)
                for ticker,g in p.groupby('ticker'):np.testing.assert_allclose(old.qlike(g,name),papers.loc[(h,period,name,ticker),'qlike'],rtol=1e-12,atol=1e-14)
                for year,g in p.groupby(p.date.dt.year):np.testing.assert_allclose(old.qlike(g,name),annual.loc[(h,period,name,year),'m17'],rtol=1e-12,atol=1e-14)
    for name in ['H38_SIGN','H38_TAIL','H38_CROSS']:
        for periods,col in [(['full'],'p2_holm3'),(['full','T2019','full_bez2022'],'p2_holm9')]:
            keys=[(h,p,name) for p in periods for h in (1,5,22)]
            np.testing.assert_allclose(old.holm([pvals[k] for k in keys]),[dm.loc[k,col] for k in keys],rtol=1e-10,atol=1e-14)
    for row in diag.itertuples():
        expected={
            'bad_full':[h for h in (1,5,22) if deltas[h,'full',row.pravilo][0]>=0],
            'bad_test':[h for h in (1,5,22) if deltas[h,'T2019',row.pravilo][0]>1e-12],
            'bad_control':[h for h in (1,5,22) if deltas[h,'full',row.pravilo][1]<0]}
        assert row.diagnostic_only
        for key,hs in expected.items():assert str(getattr(row,key))==' '.join(map(str,hs))
    print(f'H38 {checked} forecasts plus QLIKE, DM, legacy Holm, annual/paper/RMSE/MAE: PASS')


if __name__=='__main__':audit()
