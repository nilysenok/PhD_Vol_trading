"""Отдельные потери заранее заданных контролей К66C–68C."""
import argparse
import numpy as np
import pandas as pd
from . import puti,metr,znach
from .krug63_65_core import RULES
from .svod_reestrov import POP_COLS,OTK_COLS,novye_otkrytiya


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round',type=int,choices=(63,64,65));parser.add_argument('--check',action='store_true')
    args=parser.parse_args();n=args.round
    doc=puti.REPO/f'docs/plany/gibrid/krug_{n}/control';data=puti.REPO/f'data/regen/gl3v_gibrid/krug_{n}'
    if not (doc/'PLAN.md').exists():raise FileNotFoundError('Нет плана до счёта контроля')
    if not args.check and (doc/'REZ.csv').exists():raise FileExistsError('Контроли уже открыты; нужен --check')
    rows=[];tests=[]
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            for rule in RULES[n]:
                name=f'H{n}_{rule}';p=pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
                variants=[(period,p)]
                if period=='full':variants.append(('full_bez2022',p.loc[p.date.dt.year.ne(2022)]))
                for label,g in variants:
                    years=(2019,2019) if label=='T2019' else ((2017,2026) if label=='extended' else (2017,2025))
                    value=metr.m17(g,name+'_k',years)
                    rows.append(dict(h=h,period=label,pravilo=name+'_k',m17=value,delta_vs_H44_W75=value-metr.m17(g,'baseline_reference',years),n=len(g)))
                    tests.append(dict(h=h,period=label,pravilo=name+'_k',**znach.protiv_harj(g,name+'_k',h,years)))
    scores=pd.DataFrame(rows);dm=pd.DataFrame(znach.s_holm([r for r in tests if r['period']!='extended']));ext=pd.DataFrame([r for r in tests if r['period']=='extended'])
    for _,g in ext.groupby('pravilo'):ext.loc[g.index,'p2_holm3']=znach.holm(g.p2)
    pop=scores.rename(columns={'h':'gorizont'}).assign(nomer=range(1,len(scores)+1),krug=n,kartochka=f'K{n+3}C',pometka='заранее заданный контроль задержки250; не выбирается как модель')
    otk=novye_otkrytiya(pop.loc[pop.period.isin(['full','T2019'])].assign(vid='контроль'),pd.DataFrame(columns=POP_COLS),pd.DataFrame(columns=OTK_COLS))
    tables={'REZ':scores,'ZNACH':pd.concat([dm,ext],ignore_index=True),f'POPYTKI_k{n}control':pop[POP_COLS],f'OTKRYTIYA_k{n}control':otk}
    for name,t in tables.items():
        path=doc/f'{name}.csv'
        if args.check:pd.testing.assert_frame_equal(pd.read_csv(path),t.reset_index(drop=True),check_dtype=False,rtol=1e-10,atol=1e-12)
        else:t.to_csv(path,index=False)
    print(n,len(scores),'контрольных значений',flush=True)


if __name__=='__main__':main()
