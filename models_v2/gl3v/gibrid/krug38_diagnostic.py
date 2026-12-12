"""Диагностические контроли К41, без выбора правила."""
import argparse
import pandas as pd
from . import metr,puti,znach
from .krug38_core import RULES
from .svod_reestrov import POP_COLS,OTK_COLS,novye_otkrytiya


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    root=puti.REPO/'data/regen/gl3v_gibrid/krug_38'
    doc=puti.REPO/'docs/plany/gibrid/krug_38'
    scores=[];tests=[];diags=[]
    for rule in RULES:
        gain={}
        for h in (1,5,22):
            for period in ('full','T2019'):
                name=f'H38_{rule}'
                p=pd.read_parquet(root/f'{name}_{period}_h{h}.parquet')
                p['baseline']=(p.A+p.B)/2
                # K14 only serves as a benchmark, never enters this rule.
                from .krug37 import inputs
                benchmark=inputs(period,h)
                pd.testing.assert_frame_equal(p[['ticker','date']],benchmark[['ticker','date']])
                p['f_harj']=benchmark.f_harj
                subsets=[(period,p)]
                if period=='full':subsets.append(('full_bez2022',p.loc[p.date.dt.year.ne(2022)]))
                for label,g in subsets:
                    years=(2019,2019) if label=='T2019' else (2017,2025)
                    base=metr.m17(g,'baseline',years)
                    main_score=metr.m17(g,name,years)
                    control=metr.m17(g,name+'_k',years)
                    scores.append(dict(h=h,period=label,pravilo=name+'_k',m17=control,delta=control-base))
                    tests.append(dict(h=h,period=label,pravilo=name+'_k',**znach.protiv_harj(g,name+'_k',h,years)))
                    gain[h,label]=(main_score-base,control-base)
        active=[h for h in (1,5,22) if abs(gain[h,'full'][0])>1e-12]
        diags.append(dict(pravilo=f'H38_{rule}',bad_full=' '.join(str(h) for h in active if gain[h,'full'][0]>=0),
                          bad_test=' '.join(str(h) for h in active if gain[h,'T2019'][0]>1e-12),
                          bad_control=' '.join(str(h) for h in active if gain[h,'full'][1]<0),diagnostic_only=True))
    scores=pd.DataFrame(scores)
    pop=scores.rename(columns={'h':'gorizont'}).assign(nomer=range(1,len(scores)+1),krug=38,kartochka='K41C',pometka='дополнительные агрегаты заранее заданного контроля')
    opened=pop.loc[pop.period.isin(['full','T2019'])].assign(vid='контроль')
    otk=novye_otkrytiya(opened,pd.DataFrame(columns=POP_COLS),pd.DataFrame(columns=OTK_COLS))
    tables={'DIAGNOSTIKA':pd.DataFrame(diags),'CONTROL_REZ':scores,'CONTROL_ZNACH':pd.DataFrame(znach.s_holm(tests)),'POPYTKI_k38control':pop[POP_COLS],'OTKRYTIYA_k38control':otk}
    for name,t in tables.items():
        path=doc/f'{name}.csv'
        if args.check:pd.testing.assert_frame_equal(pd.read_csv(path,dtype={c:str for c in ('bad_full','bad_test','bad_control') if c in t.columns}).fillna(''),t.reset_index(drop=True).fillna(''),check_dtype=False,rtol=1e-10,atol=1e-12)
        else:t.to_csv(path,index=False)
    leaf=doc/'control'
    if not args.check:
        leaf.mkdir(exist_ok=True)
        (leaf/'OTCHET.md').write_text('Агрегаты заранее заданных контролей К41; прогнозы не менялись, выбора нет.\n')
        for name in ('POPYTKI_k38control','OTKRYTIYA_k38control'):tables[name].to_csv(leaf/f'{name}.csv',index=False)


if __name__=='__main__':main()
