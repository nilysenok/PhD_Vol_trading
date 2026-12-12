"""К39: сначала --select, затем оценка; --check воспроизводит оба шага."""
import argparse
import json
import numpy as np
import pandas as pd
from . import metr, znach
from .krug36_core import DOC,DATA,KEY,load,predict,select
from .svod_reestrov import POP_COLS,OTK_COLS,novye_otkrytiya


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--select',action='store_true')
    modes.add_argument('--check',action='store_true')
    args=parser.parse_args()
    DOC.mkdir(parents=True,exist_ok=True)
    DATA.mkdir(parents=True,exist_ok=True)
    selection,validation=select()
    choice=DOC/'VYBOR.json'
    if args.select:
        if choice.exists():raise FileExistsError('Выбор уже зафиксирован')
        choice.write_text(json.dumps(selection,ensure_ascii=False,indent=2)+'\n')
        validation.to_csv(DOC/'VALIDACIYA.csv',index=False)
        print(selection['rule'],flush=True)
        return
    if json.loads(choice.read_text())!=selection:raise ValueError('Выбор изменился')
    if not args.check and (DOC/'REZ.csv').exists():raise FileExistsError('Оценки уже открыты')
    scores=[];tests=[];annual=[];papers=[];metrics=[];manifest=[]
    for h in (1,5,22):
        for period in ('full','T2019'):
            p,m=load(period,h);manifest+=m
            if period=='T2019':p=p.loc[p.rol.eq('test2019')&p.date.dt.year.eq(2019)].copy()
            p=p.loc[p.rv.gt(0)].copy()
            rule='U' if period=='full' else selection['rule']
            p['H36']=predict(p,rule)
            p['loss']=metr.qlike(p.H36,p.rv)
            out=p[KEY+['H36','loss','A','B']].reset_index(drop=True)
            dest=DATA/f'H36_{period}_h{h}.parquet'
            if args.check:pd.testing.assert_frame_equal(pd.read_parquet(dest),out)
            else:out.to_parquet(dest,index=False)
            subsets=[(period,p)]
            if period=='full':subsets.append(('full_bez2022',p.loc[p.date.dt.year.ne(2022)]))
            for label,frame in subsets:
                years=(2019,2019) if label=='T2019' else (2017,2025)
                scores.append(dict(h=h,period=label,pravilo='H36',rule=rule,m17=metr.m17(frame,'H36',years),n=len(frame)))
                tests.append(dict(h=h,period=label,pravilo='H36',**znach.protiv_harj(frame,'H36',h,years)))
                metrics.append(dict(h=h,period=label,rmse=float(np.sqrt(np.mean((frame.H36-frame.rv)**2))),mae=float(np.mean(abs(frame.H36-frame.rv)))))
            for year,g in p.groupby(p.date.dt.year):
                annual.append(dict(h=h,period=period,year=year,m17=metr.m17(g,'H36',(year,year))))
            for ticker,g in p.groupby('ticker'):
                papers.append(dict(h=h,period=period,ticker=ticker,qlike=float(g.loss.mean())))
    scores=pd.DataFrame(scores)
    pop=scores.rename(columns={'h':'gorizont'}).assign(nomer=range(1,len(scores)+1),krug=36,kartochka='K39',pometka='отдельная пара HARJ; состав выбран после просмотра истории')
    opened=pop.loc[pop.period.isin(['full','T2019'])].assign(vid='основное')
    otk=novye_otkrytiya(opened,pd.DataFrame(columns=POP_COLS),pd.DataFrame(columns=OTK_COLS))
    tables={'REZ':scores,'ZNACH':pd.DataFrame(znach.s_holm(tests)),'PO_GODAM':pd.DataFrame(annual),
            'PO_BUMAGAM':pd.DataFrame(papers),'RMSE_MAE':pd.DataFrame(metrics),'MANIFEST':pd.DataFrame(manifest),
            'POPYTKI_k36':pop[POP_COLS],'OTKRYTIYA_k36':otk,'VALIDACIYA':validation}
    for name,t in tables.items():
        path=DOC/f'{name}.csv'
        if args.check:pd.testing.assert_frame_equal(pd.read_csv(path),t.reset_index(drop=True),check_dtype=False,rtol=1e-10,atol=1e-12)
        else:t.to_csv(path,index=False)
    print(scores.to_string(index=False),flush=True)


if __name__=='__main__':main()
