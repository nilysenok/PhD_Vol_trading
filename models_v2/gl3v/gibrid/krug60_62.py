"""К63–65: причинная ежедневная адаптация P58 [60|61|62] [--check]."""
import argparse
import numpy as np
import pandas as pd
from . import metr,puti,znach
from .krug60_pool import load,split,coverage
from .krug60_62_core import predict,WINDOWS
from .svod_reestrov import POP_COLS,OTK_COLS,novye_otkrytiya


def prove(p,n,cutoff):
    query,history,names=split(p)
    queries=query.loc[query.date.le(cutoff)].copy()
    pruned=history.loc[history.tp.lt(cutoff)].copy()
    changed=history.copy();future=changed.tp.ge(cutoff)
    changed.loc[future,'rv']*=19;changed.loc[future,names]*=7
    for window in WINDOWS:
        original,_=predict(queries,history,names,window,n)
        dropped,_=predict(queries,pruned,names,window,n)
        altered,_=predict(queries,changed,names,window,n)
        np.testing.assert_array_equal(original,dropped)
        np.testing.assert_array_equal(original,altered)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round',type=int,choices=(60,61,62))
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args();n=args.round
    doc=puti.REPO/f'docs/plany/gibrid/krug_{n}';data=puti.REPO/f'data/regen/gl3v_gibrid/krug_{n}'
    if not args.check and (doc/'REZ.csv').exists():raise FileExistsError('Оценки уже открыты; нужен --check')
    doc.mkdir(exist_ok=True,parents=True);data.mkdir(exist_ok=True,parents=True)
    scores=[];tests=[];annual=[];papers=[];metrics=[];sources=[];cov=[];excluded=[]
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            p,manifest=load(period,h);sources.append(manifest)
            row,missing=coverage(period,h);cov.append(row);excluded.append(missing)
            cutoff=pd.Timestamp('2026-01-12' if period=='extended' else '2019-05-10')
            prove(p,n,cutoff)
            if period=='full':prove(p,n,pd.Timestamp('2022-02-24'))
            query,history,names=split(p)
            for window in WINDOWS:
                name=f'H{n}_N{window}';estimate,diagnostics=predict(query,history,names,window,n)
                frame=p[['ticker','date','tp','rv','f_harj','H44_W75']].copy()
                frame[name]=estimate
                frame['baseline_reference']=p.H44_W75
                frame['baseline']=.25*p.f_harj+.75*p.B
                for key,value in diagnostics.items():frame[key]=value
                path=data/f'{name}_{period}_h{h}.parquet'
                if args.check:pd.testing.assert_frame_equal(pd.read_parquet(path),frame)
                else:frame.to_parquet(path,index=False)
                subsets=[(period,frame)]
                if period=='full':subsets.append(('full_bez2022',frame.loc[frame.date.dt.year.ne(2022)]))
                for label,g in subsets:
                    years=(2019,2019) if label=='T2019' else ((2017,2026) if label=='extended' else (2017,2025))
                    value=metr.m17(g,name,years)
                    scores.append(dict(h=h,period=label,pravilo=name,m17=value,delta_vs_H44_W75=value-metr.m17(g,'H44_W75',years),n=len(g)))
                    tests.append(dict(h=h,period=label,pravilo=name,**znach.protiv_harj(g,name,h,years)))
                    metrics.append(dict(h=h,period=label,pravilo=name,rmse=float(np.sqrt(np.mean((g[name]-g.rv)**2))),mae=float(np.mean(abs(g[name]-g.rv)))))
                for year,g in frame.groupby(frame.date.dt.year):annual.append(dict(h=h,period=period,pravilo=name,year=year,m17=metr.m17(g,name,(year,year))))
                for ticker,g in frame.groupby('ticker'):papers.append(dict(h=h,period=period,pravilo=name,ticker=ticker,qlike=float(np.mean(metr.qlike(g[name],g.rv)))))
    scores=pd.DataFrame(scores);dm=pd.DataFrame(znach.s_holm([r for r in tests if r['period']!='extended']));ext=pd.DataFrame([r for r in tests if r['period']=='extended'])
    for _,g in ext.groupby('pravilo'):ext.loc[g.index,'p2_holm3']=znach.holm(g.p2)
    pop=scores.rename(columns={'h':'gorizont'}).assign(nomer=range(1,len(scores)+1),krug=n,kartochka=f'K{n+3}',pometka='ежедневные веса по бумаге; фиксированные окна; отбор семейства после истории')
    openings=novye_otkrytiya(pop.loc[pop.period.isin(['full','T2019'])].assign(vid='основное'),pd.DataFrame(columns=POP_COLS),pd.DataFrame(columns=OTK_COLS))
    tables={'REZ':scores,'ZNACH':pd.concat([dm,ext],ignore_index=True),'RMSE_MAE':pd.DataFrame(metrics),'PO_GODAM':pd.DataFrame(annual),'PO_BUMAGAM':pd.DataFrame(papers),
            'POOL_MANIFEST':pd.concat(sources,ignore_index=True),'COVERAGE':pd.DataFrame(cov),'EXCLUDED_EXPORT_KEYS':pd.concat(excluded,ignore_index=True),f'POPYTKI_k{n}':pop[POP_COLS],f'OTKRYTIYA_k{n}':openings}
    for name,t in tables.items():
        path=doc/f'{name}.csv'
        if args.check:pd.testing.assert_frame_equal(pd.read_csv(path,parse_dates=['date'] if 'date' in t else None),t.reset_index(drop=True),check_dtype=False,rtol=1e-10,atol=1e-12)
        else:t.to_csv(path,index=False)
    print(scores.to_string(index=False),flush=True)


if __name__=='__main__':main()
