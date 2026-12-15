"""Девять уже открытых правил с исходной значимостью. Приложение Г-005."""
import argparse
import hashlib

import numpy as np
import pandas as pd

from . import metr,znach
from .krug66_68 import DATA,ROOT,HS
from .paket_h37_core import KEY,PERIODS,frame,benchmarks,metrics,pairwise

DOC = ROOT/'paket/G005_DM'
OUT = DATA/'paket/G005_DM'
NAMES = ('H64_HOLIDAY','H72_ALL','H72_PUBLIC','H72_KNOWN','H73_SAT',
         'H73_FIRST','H73_JOINT','H74_STOCK','H74_RECENT')


def decomposition(p,d,rule):
    pd.testing.assert_frame_equal(p[KEY],d[KEY],check_dtype=False,check_exact=True)
    m = np.ones(len(d)) if rule=='H64_HOLIDAY' else d.M
    div = d.add_HOLIDAY if rule=='H64_HOLIDAY' else d.baseline_reference-d.baseline
    g = pd.DataFrame(dict(wK=.25*m,wL=.75*m,k=.25*m*p.HARJ_K14,
                          l=.75*m*p.LightGBM_component,D=div))
    np.testing.assert_allclose(g.k+g.l+g.D,d[rule],rtol=3e-14,atol=1.e-16)
    return g


def store_table(path,t,check,manifest):
    t = t.reset_index(drop=True).rename_axis(columns=None)
    t.columns = t.columns.map(str)
    if path.suffix=='.parquet':
        if check:
            pd.testing.assert_frame_equal(pd.read_parquet(path),t,check_exact=True)
        elif not path.exists():
            t.to_parquet(path,index=False)
        else:
            raise FileExistsError(path)
    elif check:
        dates = list(t.select_dtypes(include='datetime').columns)
        pd.testing.assert_frame_equal(pd.read_csv(path,parse_dates=dates),t,
                                      check_dtype=False,rtol=1e-10,atol=1e-12)
    else:
        t.to_csv(path,index=False,mode='x')
    manifest.append(dict(file=path.name,n=len(t),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))


def compare(p,period,h,rule,loss,controls):
    all_loss = dict(controls,H37_G=loss)
    rows = pairwise(p,all_loss,period,h)
    if period=='full':
        mask = p.date.dt.year.ne(2022)
        reduced = {k:np.asarray(v)[mask] for k,v in all_loss.items()}
        rows += pairwise(p.loc[mask],reduced,'full_bez2022',h)
    return [dict(rule=rule,**row) for row in rows]


def adjusted(tests):
    pair = pd.DataFrame(tests)
    for _,g in pair.groupby(['rule','period','model']):
        if len(g)!=3:
            raise ValueError('Ожидалось три сравнения')
        pair.loc[g.index,'p2_holm3'] = znach.holm(g.p2)
    closed = pair.model.isin(['HARJ_K14','LightGBM_closed','XGBoost_shared'])
    for _,g in pair.loc[closed].groupby(['rule','period']):
        if len(g)!=9:
            raise ValueError('Ожидалось девять сравнений')
        pair.loc[g.index,'p2_holm_closed_family'] = znach.holm(g.p2)
        pair.loc[g.index,'closed_family_size'] = len(g)
    return pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    check = parser.parse_args().check
    build(check,DOC,OUT,NAMES,lambda p,d,rule,period,h:decomposition(p,d,rule))


def build(check,doc,out,names,parts_for):
    doc.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    summary,annual,papers,parts,tests,manifest = [],[],[],[],[],[]
    for h in HS:
        for period in PERIODS:
            p = frame(period,h)
            pred,losses = benchmarks(p,period,h)
            del pred['H37_G'],losses['H37_G']
            controls = losses.copy()
            strategy = p[['ticker','date','HARJ_K14','LightGBM_component']].copy()
            facts = p[KEY].copy()
            for rule in names:
                i = rule.partition('_')[0][1:]
                path = DATA/f'krug_{i}/{rule}_{period}_h{h}.parquet'
                if int(i)>=588:
                    from .compact588 import read_registered
                    d = read_registered(path)
                else:
                    d = pd.read_parquet(path)
                g = parts_for(p,d,rule,period,h)
                strategy[rule] = pred[rule] = d[rule].to_numpy()
                for col in g:
                    strategy[f'{col}_{rule}'] = g[col]
                facts[f'loss_{rule}'] = losses[rule] = metr.qlike(d[rule],p.rv)
                parts.append(g.groupby(p.date).mean().reset_index().assign(period=period,h=h,rule=rule))
                tests.extend(compare(p,period,h,rule,losses[rule],controls))
            for model,f in pred.items():
                lg = np.asarray(losses[model])
                key = dict(period=period,h=h,model=model)
                row = dict(**key,**metrics(p,f,lg))
                if model in names:
                    i = model.partition('_')[0][1:]
                    r = pd.read_csv(ROOT/f'krug_{i}/REZ.csv')
                    ref = r.loc[r.pravilo.eq(model)&r.h.eq(h)&r.period.eq(period),'m17'].item()
                    np.testing.assert_allclose(row['QLIKE'],ref,atol=1e-12,rtol=0.)
                summary.append(row)
                for year,g in p.groupby(p.date.dt.year):
                    annual.append(dict(**key,year=year,**metrics(g,f[g.index],lg[g.index])))
                for ticker,g in p.groupby('ticker'):
                    papers.append(dict(**key,ticker=ticker,**metrics(g,f[g.index],lg[g.index])))
            for name,t in [('STRATEGY',strategy),('FACTS',facts)]:
                store_table(out/f'{name}_{period}_h{h}.parquet',t,check,manifest)
            print(period,h,len(p),flush=True)
    pair = adjusted(tests)
    summary = pd.DataFrame(summary)
    wide = summary.pivot(index=['period','model'],columns='h',values=['QLIKE','RMSE x1e4','MAE x1e4','n'])
    wide.columns = [f'{metric} h={h}' for metric,h in wide.columns]
    wide = wide.reset_index()
    m = summary.melt(id_vars=['period','model','h'],value_vars=['QLIKE','RMSE x1e4','MAE x1e4'],var_name='metric')
    tab = m.assign(row=m.metric+' '+m.model).pivot(index=['period','row'],columns='h',values='value').reset_index()
    parts = pd.concat(parts,ignore_index=True)
    keys = ['period','h','date','rule']
    tables = dict(PO_GODAM=pd.DataFrame(annual),PO_BUMAGAM=pd.DataFrame(papers),SUMMARY=summary,
                  POPARNO=pair,VESA_VO_VREMENI=parts[keys+['wK','wL']],VKLAD_KOMPONENT=parts[keys+['k','l','D']],
                  TABL_3_5=wide[wide.period.eq('T2019')],TABL_3_6=wide[wide.period.ne('T2019')],
                  TABL_3_7=pair,TABL_3_8=tab)
    for name,t in tables.items():
        store_table(doc/f'{name}.csv',t,check,manifest)
    store_table(doc/'MANIFEST.csv',pd.DataFrame(manifest),check,[])


if __name__=='__main__':
    main()
