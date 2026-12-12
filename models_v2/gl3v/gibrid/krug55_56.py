"""К58–59: опубликованные рекомендации на приближённой сетке будней."""
import argparse
import hashlib
import numpy as np
import pandas as pd
from . import metr,puti,znach
from .krug55_56_core import RULES,EVENT,PRICE,events,prices,prepare,forecast,prove_future
from .krug55_prices import corporate_manifest
from .svod_reestrov import POP_COLS,OTK_COLS,novye_otkrytiya


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round',type=int,choices=(55,56))
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args();n=args.round
    doc=puti.REPO/f'docs/plany/gibrid/krug_{n}'
    data=puti.REPO/f'data/regen/gl3v_gibrid/krug_{n}'
    if not args.check and (doc/'REZ.csv').exists():raise FileExistsError('Оценки уже открыты')
    doc.mkdir(parents=True,exist_ok=True);data.mkdir(parents=True,exist_ok=True)
    scores=[];tests=[];annual=[];papers=[];metrics=[];coverage=[]
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            raw=prepare(period,h)
            cutoff=pd.Timestamp('2026-01-12' if period=='extended' else '2019-05-10')
            prove_future(raw,h,n,cutoff)
            p=forecast(raw,h,n)
            for rule in RULES[n]:
                name=f'H{n}_{rule}'
                out=p[['ticker','date','tp','rv','A','B','f_harj','baseline','baseline_reference',name,f'add_{rule}','price','price_date','projected_date',f'risk_floor_{rule}',f'risk_date_{rule}']].assign(loss=metr.qlike(p[name],p.rv))
                path=data/f'{name}_{period}_h{h}.parquet'
                if args.check:pd.testing.assert_frame_equal(pd.read_parquet(path),out)
                else:out.to_parquet(path,index=False)
                coverage.append(dict(h=h,period=period,pravilo=name,changed=int(p[f'add_{rule}'].gt(0).sum()),events=len(events()),risk_history_rows=int(p[f'risk_floor_{rule}'].notna().sum()),floor_active=int(p[f'risk_floor_{rule}'].gt(p.baseline).sum())))
                subsets=[(period,p)]
                if period=='full':subsets.append(('full_bez2022',p.loc[p.date.dt.year.ne(2022)]))
                for label,g in subsets:
                    years=(2019,2019) if label=='T2019' else ((2017,2026) if label=='extended' else (2017,2025))
                    value=metr.m17(g,name,years)
                    scores.append(dict(h=h,period=label,pravilo=name,m17=value,delta=value-metr.m17(g,'baseline',years),delta_vs_H44_W75=value-metr.m17(g,'baseline_reference',years),n=len(g)))
                    tests.append(dict(h=h,period=label,pravilo=name,**znach.protiv_harj(g,name,h,years)))
                    metrics.append(dict(h=h,period=label,pravilo=name,rmse=float(np.sqrt(np.mean((g[name]-g.rv)**2))),mae=float(np.mean(abs(g[name]-g.rv)))))
                for year,g in p.groupby(p.date.dt.year):
                    annual.append(dict(h=h,period=period,pravilo=name,year=year,m17=metr.m17(g,name,(year,year))))
                for ticker,g in p.groupby('ticker'):
                    papers.append(dict(h=h,period=period,pravilo=name,ticker=ticker,qlike=float(np.mean(metr.qlike(g[name],g.rv)))))
    scores=pd.DataFrame(scores)
    dm=pd.DataFrame(znach.s_holm([r for r in tests if r['period']!='extended']))
    ext=pd.DataFrame([r for r in tests if r['period']=='extended'])
    for _,g in ext.groupby('pravilo'):ext.loc[g.index,'p2_holm3']=znach.holm(g.p2)
    pop=scores.rename(columns={'h':'gorizont'}).assign(nomer=range(1,len(scores)+1),krug=n,kartochka=f'K{n+3}',pometka='фиксированное правило, неполный набор рекомендаций, приближённые будни')
    opened=pop.loc[pop.period.isin(['full','T2019'])].assign(vid='основное')
    otk=novye_otkrytiya(opened,pd.DataFrame(columns=POP_COLS),pd.DataFrame(columns=OTK_COLS))
    manifest=pd.DataFrame([dict(source=str(EVENT)+'#allowed_verified_fields',sha256=hashlib.sha256(events().to_csv(index=False).encode()).hexdigest()),dict(source=str(PRICE)+'#ticker,date,close;date<=2026-02-03',sha256=hashlib.sha256(prices().sort_values(['ticker','date']).to_csv(index=False).encode()).hexdigest())])
    tables={'REZ':scores,'ZNACH':pd.concat([dm,ext],ignore_index=True),'RMSE_MAE':pd.DataFrame(metrics),
            'PO_GODAM':pd.DataFrame(annual),'PO_BUMAGAM':pd.DataFrame(papers),'COVERAGE':pd.DataFrame(coverage),'MANIFEST':manifest,
            f'POPYTKI_k{n}':pop[POP_COLS],f'OTKRYTIYA_k{n}':otk}
    tables['CORPORATE_MANIFEST']=corporate_manifest()
    for name,t in tables.items():
        path=doc/f'{name}.csv'
        if args.check:pd.testing.assert_frame_equal(pd.read_csv(path),t.reset_index(drop=True),check_dtype=False,rtol=1e-10,atol=1e-12)
        else:t.to_csv(path,index=False)
    print(scores.to_string(index=False),flush=True)


if __name__=='__main__':main()
