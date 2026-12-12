"""Independent frozen K11/K14 validation and H36 results."""
from pathlib import Path
import hashlib
import json
import re
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('old',Path(__file__).with_name('krug31.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
SOURCE=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady')
DOC=Path('docs/plany/gibrid/krug_36');DATA=Path('data/regen/gl3v_gibrid/krug_36')
NAMES=['K11.Jl15','K14.L6250.J5-6-8-10-12.W62.U125']


def load(period,h,val=False):
    hashes=dict(re.findall(r'(HARJ_\S+\.parquet) — ([0-9a-f]{64})',(SOURCE/'README.md').read_text()))
    rows=[]
    for name in NAMES:
        filename=f'HARJ_{name}_{"T2019_" if period=="T2019" else ""}h{h}.parquet'
        path=SOURCE/filename
        assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[filename]
        filters=[('rol','==','val2018'),('date','>=',pd.Timestamp('2018-01-01')),('date','<',pd.Timestamp('2019-01-01')),('tp','<=',pd.Timestamp('2018-12-31'))] if val else None
        p=pd.read_parquet(path,filters=filters)
        assert not p.duplicated(['ticker','date']).any()
        rows.append(p)
    a,b=rows
    pd.testing.assert_frame_equal(a[['ticker','date','tp','rv']],b[['ticker','date','tp','rv']])
    if period=='T2019':
        pd.testing.assert_series_equal(a.rol,b.rol)
        assert a.step.eq(2019).all() and b.step.eq(2019).all()
    return a.assign(A=a.f,B=b.f,f_harj=b.f).loc[lambda p:p.rv.gt(0)].reset_index(drop=True)


def mixtures(p):
    return {'U':(p.A+p.B)/2,'L':np.sqrt(p.A*p.B),'G':2*p.A*p.B/(p.A+p.B)}


def selection():
    sums={k:0. for k in ('U','L','G')};table=[]
    for h in (1,5,22):
        p=load('T2019',h,True)
        assert p.tp.max()<=pd.Timestamp('2018-12-31')
        for rule,f in mixtures(p).items():
            q=p.assign(estimate=f);value=old.qlike(q,'estimate');sums[rule]+=value
            table.append(dict(h=h,rule=rule,m17=value,n=len(p),max_tp=str(p.tp.max().date())))
    return min(sums,key=sums.get),sums,pd.DataFrame(table)


def audit():
    winner,sums,val=selection();choice=json.loads((DOC/'VYBOR.json').read_text())
    assert winner==choice['rule'] and choice['full_rule']=='U'
    assert hashlib.sha256((DOC.parent/'kartochki/K39_krug36.md').read_bytes()).hexdigest()==choice['card_sha256']
    for rule in sums:np.testing.assert_allclose(sums[rule],choice['validation_sums'][rule],atol=1e-14)
    pd.testing.assert_frame_equal(val,pd.read_csv(DOC/'VALIDACIYA.csv'),check_dtype=False,rtol=1e-12,atol=1e-14)
    print('Independent pretest selection:',winner,sums)
    rez=pd.read_csv(DOC/'REZ.csv').set_index(['h','period'])
    dm=pd.read_csv(DOC/'ZNACH.csv').set_index(['h','period'])
    err=pd.read_csv(DOC/'RMSE_MAE.csv').set_index(['h','period'])
    paper=pd.read_csv(DOC/'PO_BUMAGAM.csv').set_index(['h','period','ticker'])
    annual=pd.read_csv(DOC/'PO_GODAM.csv').set_index(['h','period','year'])
    pvals={};checked=0
    for h in (1,5,22):
        for period in ('full','T2019'):
            p=load(period,h)
            if period=='T2019':p=p.loc[p.rol.eq('test2019')&p.date.dt.year.eq(2019)].copy()
            p['H36']=mixtures(p)['U' if period=='full' else winner]
            saved=pd.read_parquet(DATA/f'H36_{period}_h{h}.parquet')
            np.testing.assert_allclose(p.H36,saved.H36,rtol=1e-13,atol=1e-14);checked+=len(p)
            subsets=[(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else [])
            for label,g in subsets:
                np.testing.assert_allclose(old.qlike(g,'H36'),rez.loc[(h,label),'m17'],rtol=1e-12,atol=1e-14)
                pvals[h,label]=old.pvalue(g,'H36',h)
                np.testing.assert_allclose(pvals[h,label],dm.loc[(h,label),'p2'],rtol=1e-10,atol=1e-14)
                np.testing.assert_allclose([np.sqrt(np.mean((g.H36-g.rv)**2)),np.mean(abs(g.H36-g.rv))],err.loc[(h,label),['rmse','mae']],rtol=1e-12,atol=1e-14)
            for ticker,g in p.groupby('ticker'):np.testing.assert_allclose(old.qlike(g,'H36'),paper.loc[(h,period,ticker),'qlike'],rtol=1e-12,atol=1e-14)
            for year,g in p.groupby(p.date.dt.year):np.testing.assert_allclose(old.qlike(g,'H36'),annual.loc[(h,period,year),'m17'],rtol=1e-12,atol=1e-14)
    for periods,col in [(['full'],'p2_holm3'),(['full','T2019','full_bez2022'],'p2_holm9')]:
        keys=[(h,p) for p in periods for h in (1,5,22)]
        np.testing.assert_allclose(old.holm([pvals[k] for k in keys]),[dm.loc[k,col] for k in keys],rtol=1e-10,atol=1e-14)
    print(f'H36 {checked} forecasts plus QLIKE, DM, legacy Holm, annual/paper/RMSE/MAE: PASS')


if __name__=='__main__':audit()
