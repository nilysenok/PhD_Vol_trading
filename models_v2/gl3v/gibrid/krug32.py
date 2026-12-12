"""К35: python3 -m models_v2.gl3v.gibrid.krug32 [--check]."""
import argparse
import numpy as np
import pandas as pd
from . import krug7_g7, metr, puti, znach
from .krug28_core import read_rows, KEYS
from .krug32_core import forecasts, prove_future, LAYERS
from .svod_reestrov import POP_COLS, OTK_COLS, novye_otkrytiya

DOC = puti.REPO / 'docs/plany/gibrid/krug_32'
DATA = puti.REPO / 'data/regen/gl3v_gibrid/krug_32'
VARIANTS = ('G28',) + tuple(f'G32_{s}{k}' for s in LAYERS for k in ('','_k'))
HIST = 'pul2026_2017_2025'


def inputs(h, period):
    p = read_rows(28,'G28',period,h)
    panel_period = 'full' if period == HIST else period
    base = krug7_g7.pan7(panel_period,h)[KEYS[:3]+['f_harj']]
    p = p.merge(base,on=KEYS[:3],how='left',validate='one_to_one')
    if h != 1:
        lead = read_rows(28,'G28',period,1)
        lead = lead.assign(lead_u=np.log(lead.rv/lead.f)).rename(columns={'tp':'lead_tp'})
        p = p.merge(lead[['ticker','date','lead_tp','lead_u']],on=['ticker','date'],how='left',validate='one_to_one')
        p['lead_missing'] = p[['lead_tp','lead_u']].isna().any(axis=1)
    return p


def calculate():
    frames = {}
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            p = (pd.concat([inputs(h,HIST),inputs(h,'Y2026')],ignore_index=True)
                 if period == 'extended' else inputs(h,period))
            if p['f_harj'].isna().any():
                raise ValueError('Нет HAR-J')
            if p[['date','tp']].max().max() > pd.Timestamp('2026-02-03'):
                raise ValueError('Дата вне разрешённого периода')
            cutoff = pd.Timestamp('2026-01-12' if period == 'extended' else '2019-05-10')
            prove_future(p,cutoff)
            if period == 'full':
                prove_future(p,pd.Timestamp('2022-02-24'))
            frames[h,period] = forecasts(p)
        frames[h,'full_bez2022'] = frames[h,'full'].loc[lambda p:p.date.dt.year.ne(2022)]
    return frames


def evaluate(frames):
    scores, tests = [], []
    for (h,period),p in frames.items():
        years = (int(p.date.dt.year.min()),int(p.date.dt.year.max()))
        base = metr.m17(p,'G28',years)
        for name in VARIANTS:
            value = metr.m17(p,name,years)
            scores.append(dict(h=h,period=period,pravilo=name,m17=value,delta=value-base,n=len(p)))
            tests.append(dict(h=h,period=period,pravilo=name,**znach.protiv_harj(p,name,h,years)))
    dm = pd.DataFrame(znach.s_holm([r for r in tests if r['period']!='extended']))
    ext = pd.DataFrame([r for r in tests if r['period']=='extended'])
    for _,g in ext.groupby('pravilo'):
        ext.loc[g.index,'p2_holm3'] = znach.holm(g.p2)
    return pd.DataFrame(scores),pd.concat([dm,ext],ignore_index=True)


def select(frames,scores):
    ix = scores.set_index(['h','period','pravilo'])
    decisions = []
    for layer in LAYERS:
        name = f'G32_{layer}'
        active = [h for h in (1,5,22) if np.any(np.abs(frames[h,'full'][name]/frames[h,'full']['G28']-1)>1e-12)]
        bad_full = [h for h in active if ix.loc[h,'full',name]['delta']>=0]
        bad_test = [h for h in active if ix.loc[h,'T2019',name]['delta']>1e-12]
        bad_ctrl = [h for h in active if ix.loc[h,'full',name+'_k']['delta']<0]
        gain = -sum(ix.loc[h,'full',name]['delta'] for h in active)
        decisions.append(dict(pravilo=name,active=' '.join(map(str,active)),bad_full=' '.join(map(str,bad_full)),bad_test=' '.join(map(str,bad_test)),bad_control=' '.join(map(str,bad_ctrl)),gain=gain,accepted=bool(active and not(bad_full or bad_test or bad_ctrl))))
    winner = max((d for d in decisions if d['accepted']), key=lambda d:d['gain'],default={'pravilo':'G28'})['pravilo']
    return pd.DataFrame(decisions).assign(winner=winner),winner


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if not args.check and (DOC/'REZ.csv').exists():
        raise FileExistsError('Оценки уже открыты; используйте --check')
    frames=calculate()
    scores,dm=evaluate(frames)
    decisions,winner=select(frames,scores)
    pop=scores[scores.pravilo.ne('G28')].rename(columns={'h':'gorizont'}).copy()
    pop=pop.assign(nomer=range(1,len(pop)+1),krug=32,kartochka='K35',pometka='отбор по full и тесту 2019 на уровне семейств')
    opened=pop[pop.period.isin(['full','T2019'])].copy()
    opened['vid']=np.where(opened.pravilo.str.endswith('_k'),'контроль','основное')
    otk=novye_otkrytiya(opened,pd.DataFrame(columns=POP_COLS),pd.DataFrame(columns=OTK_COLS))
    tables={'REZ':scores,'ZNACH':dm,'RESHENIE':decisions,'POPYTKI_k32':pop[POP_COLS],'OTKRYTIYA_k32':otk}
    DOC.mkdir(parents=True,exist_ok=True)
    DATA.mkdir(parents=True,exist_ok=True)
    for name,t in tables.items():
        path=DOC/f'{name}.csv'
        if args.check:
            pd.testing.assert_frame_equal(pd.read_csv(path).fillna(''),t.reset_index(drop=True).fillna(''),check_dtype=False,rtol=1e-10,atol=1e-12)
        else:
            t.to_csv(path,index=False)
    for (h,period),p in frames.items():
        if period=='full_bez2022':
            continue
        p=p.assign(G32=p[winner])
        path=DATA/f'PRED_{period}_h{h}.parquet'
        if args.check:
            pd.testing.assert_frame_equal(pd.read_parquet(path),p)
        else:
            p.to_parquet(path,index=False)
    print(decisions.to_string(index=False),flush=True)
    print(scores[scores.pravilo.isin(['G28',winner])].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
