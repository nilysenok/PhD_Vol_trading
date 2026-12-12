"""Пакет ранее рассчитанного H37_G [--check]."""
import argparse
import numpy as np
import pandas as pd
from . import znach
from .paket_h37_core import DOC,DATA,KEY,PERIODS,frame,benchmarks,metrics,pairwise
from .svod_reestrov import POP_COLS,OTK_COLS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    DOC.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    summary=[];annual=[];papers=[];weights=[];contributions=[];tests=[]
    for h in (1,5,22):
        for period in PERIODS:
            p=frame(period,h);pred,losses=benchmarks(p,period,h)
            tests+=pairwise(p,losses,period,h)
            if period=='full':
                mask=p.date.dt.year.ne(2022)
                tests+=pairwise(p.loc[mask],{k:np.asarray(v)[mask] for k,v in losses.items()},'full_bez2022',h)
            for model,f in pred.items():
                summary.append(dict(period=period,h=h,model=model,**metrics(p,f,losses[model])))
                for year,g in p.groupby(p.date.dt.year):
                    annual.append(dict(period=period,h=h,model=model,year=year,**metrics(g,np.asarray(f)[g.index],np.asarray(losses[model])[g.index])))
                for ticker,g in p.groupby('ticker'):
                    papers.append(dict(period=period,h=h,model=model,ticker=ticker,**metrics(g,np.asarray(f)[g.index],np.asarray(losses[model])[g.index])))
            for date,g in p.groupby('date'):
                for name in ('w_K11','w_K14','w_LGBM'):
                    weights.append(dict(period=period,h=h,date=date,component=name,weight=float(g[name].mean())))
                for name in p.filter(like='contribution_').columns:
                    contributions.append(dict(period=period,h=h,date=date,component=name,mean_forecast_contribution=float(g[name].mean())))
            path=DATA/f'H37_G_{period}_h{h}.parquet'
            out=p.assign(loss=losses['H37_G'])
            if args.check:pd.testing.assert_frame_equal(pd.read_parquet(path),out)
            else:out.to_parquet(path,index=False)
    summary=pd.DataFrame(summary);pair=pd.DataFrame(tests)
    for _,g in pair.groupby(['period','model']):pair.loc[g.index,'p2_holm3']=znach.holm(g.p2)
    closed=pair.model.isin(['HARJ_K14','LightGBM_closed','XGBoost_shared'])
    for _,g in pair.loc[closed].groupby('period'):
        pair.loc[g.index,'p2_holm_closed_family']=znach.holm(g.p2)
        pair.loc[g.index,'closed_family_size']=len(g)
    wide=summary.pivot(index=['period','model'],columns='h',values=['QLIKE','RMSE x1e4','MAE x1e4','n'])
    wide.columns=[f'{metric} h={h}' for metric,h in wide.columns]
    wide=wide.reset_index()
    tab38=summary.melt(id_vars=['period','model','h'],value_vars=['QLIKE','RMSE x1e4','MAE x1e4'],var_name='metric')
    tab38['row']=tab38.metric+' '+tab38.model
    tab38=tab38.pivot(index=['period','row'],columns='h',values='value').reset_index()
    tables={'PO_GODAM':pd.DataFrame(annual),'PO_BUMAGAM':pd.DataFrame(papers),'VESA_VO_VREMENI':pd.DataFrame(weights),
            'VKLAD_KOMPONENT':pd.DataFrame(contributions),'POPARNO':pair,'SUMMARY':summary,
            'TABL_3_5':wide.loc[wide.period.eq('T2019')].reset_index(drop=True),
            'TABL_3_6':wide.loc[wide.period.isin(['full','extended'])].reset_index(drop=True),
            'TABL_3_7':pair,'TABL_3_8':tab38}
    # This package adds descriptive aggregates; main forecast metrics were opened in round37.
    package_scores=summary.rename(columns={'h':'gorizont','model':'pravilo','QLIKE':'m17'})
    pop=package_scores.assign(nomer=range(1,len(package_scores)+1),krug=37,kartochka='PKH37G',pometka='описательные агрегаты ранее открытых прогнозов, без нового правила')
    tables['POPYTKI_pkh37g']=pop[POP_COLS]
    tables['OTKRYTIYA_pkh37g']=pd.DataFrame(columns=OTK_COLS)
    for name,t in tables.items():
        t=t.rename_axis(columns=None)
        path=DOC/f'{name}.csv'
        if args.check:
            dates=list(t.select_dtypes(include='datetime').columns)
            saved=pd.read_csv(path,parse_dates=dates)
            saved.columns=saved.columns.map(str);expected=t.reset_index(drop=True).copy();expected.columns=expected.columns.map(str)
            pd.testing.assert_frame_equal(saved,expected,check_dtype=False,rtol=1e-10,atol=1e-12)
        else:t.to_csv(path,index=False)
    print(summary.loc[summary.model.eq('H37_G')].to_string(index=False),flush=True)


if __name__=='__main__':main()
