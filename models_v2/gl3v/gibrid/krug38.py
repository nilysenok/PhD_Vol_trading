"""К41: три заранее фиксированные смеси HAR-J и LightGBM."""
import argparse
import numpy as np
import pandas as pd
from . import chtenie,metr,puti,znach
from .krug36_core import load,KEY
from .krug38_core import predict,prove_future,RULES
from .svod_reestrov import POP_COLS,OTK_COLS,novye_otkrytiya

DOC=puti.REPO/'docs/plany/gibrid/krug_38'
DATA=puti.REPO/'data/regen/gl3v_gibrid/krug_38'


def inputs(period,h):
    p,_=load(period,h)
    lg,_=chtenie.zagruzit('lgbm',period,h,bez_signala=True)
    if period=='T2019':
        p=p.loc[p.rol.eq('test2019')&p.date.dt.year.eq(2019)].copy()
        lg=lg.loc[lg.rol.eq('test2019')&lg.date.dt.year.eq(2019)].copy()
    p=p.loc[p.rv.gt(0)].sort_values(['ticker','date']).reset_index(drop=True)
    lg=lg.loc[lg.rv.gt(0)].sort_values(['ticker','date']).reset_index(drop=True)
    pd.testing.assert_frame_equal(p[KEY],lg[KEY],check_dtype=False)
    return p.assign(A=(p.A+p.B)/2,B=lg.f)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if not args.check and (DOC/'REZ.csv').exists():raise FileExistsError('Оценки уже открыты')
    DOC.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    scores=[];tests=[];annual=[];papers=[];metrics=[]
    for h in (1,5,22):
        for period in ('full','T2019'):
            p=inputs(period,h)
            prove_future(p,pd.Timestamp('2019-05-10'))
            for rule in RULES:
                name=f'H38_{rule}'
                p[name]=predict(p,rule)
                p[name+'_k']=predict(p,rule,True)
                out=p[KEY+['A','B',name,name+'_k']].assign(loss=metr.qlike(p[name],p.rv))
                path=DATA/f'{name}_{period}_h{h}.parquet'
                if args.check:pd.testing.assert_frame_equal(pd.read_parquet(path),out)
                else:out.to_parquet(path,index=False)
                subsets=[(period,p)]
                if period=='full':subsets.append(('full_bez2022',p.loc[p.date.dt.year.ne(2022)]))
                for label,g in subsets:
                    years=(2019,2019) if label=='T2019' else (2017,2025)
                    scores.append(dict(h=h,period=label,pravilo=name,m17=metr.m17(g,name,years),n=len(g)))
                    tests.append(dict(h=h,period=label,pravilo=name,**znach.protiv_harj(g,name,h,years)))
                    metrics.append(dict(h=h,period=label,pravilo=name,rmse=float(np.sqrt(np.mean((g[name]-g.rv)**2))),mae=float(np.mean(abs(g[name]-g.rv)))))
                for year,g in p.groupby(p.date.dt.year):
                    annual.append(dict(h=h,period=period,pravilo=name,year=year,m17=metr.m17(g,name,(year,year))))
                for ticker,g in p.groupby('ticker'):
                    papers.append(dict(h=h,period=period,pravilo=name,ticker=ticker,qlike=float(np.mean(metr.qlike(g[name],g.rv)))))
    scores=pd.DataFrame(scores)
    pop=scores.rename(columns={'h':'gorizont'}).assign(nomer=range(1,len(scores)+1),krug=38,kartochka='K41',pometka='фиксированные смеси; состав предложен после истории')
    opened=pop.loc[pop.period.isin(['full','T2019'])].assign(vid='основное')
    otk=novye_otkrytiya(opened,pd.DataFrame(columns=POP_COLS),pd.DataFrame(columns=OTK_COLS))
    tables={'REZ':scores,'ZNACH':pd.DataFrame(znach.s_holm(tests)),'RMSE_MAE':pd.DataFrame(metrics),
            'PO_GODAM':pd.DataFrame(annual),'PO_BUMAGAM':pd.DataFrame(papers),
            'POPYTKI_k38':pop[POP_COLS],'OTKRYTIYA_k38':otk}
    for name,t in tables.items():
        path=DOC/f'{name}.csv'
        if args.check:pd.testing.assert_frame_equal(pd.read_csv(path),t.reset_index(drop=True),check_dtype=False,rtol=1e-10,atol=1e-12)
        else:t.to_csv(path,index=False)
    print(scores.to_string(index=False),flush=True)


if __name__=='__main__':main()
