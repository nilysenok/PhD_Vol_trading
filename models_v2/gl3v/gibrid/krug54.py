"""Диагностический круг54, без сохранения oracle-прогнозов [--check]."""
import argparse
import numpy as np
import pandas as pd
from . import puti
from .krug1 import CELI
from .krug54_core import calculate,m17_loss
from .svod_reestrov import POP_COLS,OTK_COLS,novye_otkrytiya

DOC=puti.REPO/'docs/plany/gibrid/krug_54'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if not args.check and (DOC/'REZ.csv').exists():raise FileExistsError('Границы уже открыты; используйте --check')
    DOC.mkdir(parents=True,exist_ok=True)
    scores=[];annual=[];papers=[];coverage=[];manifest=[]
    for period in ('full','T2019'):
        for h in (1,5,22):
            keys,losses,cov,sources=calculate(period,h)
            coverage+=cov;manifest+=sources
            for j,loss in enumerate(losses,1):
                name=f'LB54_C{j}';value=m17_loss(keys,loss);target=CELI[period,h]
                scores.append(dict(period=period,h=h,pravilo=name,m17=value,target=target,gap=value-target,blocked=value-target>1e-10,n=len(keys),diagnostic_only=True))
                for year,g in keys.groupby(keys.date.dt.year):
                    annual.append(dict(period=period,h=h,pravilo=name,year=year,lower_bound=m17_loss(g,np.asarray(loss)[g.index]),n=len(g)))
                for ticker,g in keys.groupby('ticker'):
                    papers.append(dict(period=period,h=h,pravilo=name,ticker=ticker,lower_bound=float(np.mean(np.asarray(loss)[g.index])),n=len(g)))
    scores=pd.DataFrame(scores)
    proof=scores.groupby('pravilo').agg(blocked_for_all_six=('blocked','any'),blocked_numbers=('blocked','sum'),max_gap=('gap','max')).reset_index()
    pop=scores.rename(columns={'h':'gorizont'}).assign(nomer=range(1,len(scores)+1),krug=54,kartochka='K57',pometka='диагностическая нижняя граница класса; не прогноз и не кандидат')
    opened=pop.assign(vid='диагностическая нижняя граница')
    otk=novye_otkrytiya(opened,pd.DataFrame(columns=POP_COLS),pd.DataFrame(columns=OTK_COLS))
    tables={'REZ':scores,'PROOF':proof,'PO_GODAM':pd.DataFrame(annual),'PO_BUMAGAM':pd.DataFrame(papers),
            'COVERAGE':pd.DataFrame(coverage),'ADDITION_MANIFEST':pd.DataFrame(manifest),
            'POPYTKI_k54':pop[POP_COLS],'OTKRYTIYA_k54':otk}
    for name,t in tables.items():
        path=DOC/f'{name}.csv'
        if args.check:pd.testing.assert_frame_equal(pd.read_csv(path),t.reset_index(drop=True),check_dtype=False,rtol=1e-10,atol=1e-12)
        else:t.to_csv(path,index=False)
    print(scores.to_string(index=False),flush=True)
    print(proof.to_string(index=False),flush=True)


if __name__=='__main__':main()
