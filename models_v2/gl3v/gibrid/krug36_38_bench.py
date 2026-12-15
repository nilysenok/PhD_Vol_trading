"""Бенчмарки строгих ветвей: вход XGB только full, никогда не признаки."""
import argparse
import pandas as pd
from . import chtenie,metr,puti,znach


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round',type=int)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.round<588 and args.round not in (*range(36,54),55,56,*range(60,90),*range(93,588)):
        parser.error('Unsupported round')
    root=puti.REPO/'data/regen/gl3v_gibrid'/f'krug_{args.round}'
    rows=[]
    for h in (1,5,22):
        if args.round>=588:
            from . import compact588
            token=compact588.registry(args.round)[f'full_h{h}']
            frames=compact588.read_group(args.round,'full',h,token).values()
        else:
            paths=sorted(root.glob(f'H{args.round}*_full_h{h}.parquet'))
            frames=(pd.read_parquet(path) for path in paths)
        for p in frames:
            cols=[s for s in p.columns if s.startswith(f'H{args.round}') and not s.endswith('_k')]
            if len(cols)!=1:raise ValueError('Неоднозначный прогноз')
            name=cols[0]
            for benchmark in ('harj','xgb','lgbm'):
                base,losses=chtenie.zagruzit(benchmark,'full',h)
                base=base.merge(losses[['ticker','date','loss']].rename(columns={'loss':'benchmark_loss'}),on=['ticker','date'],validate='one_to_one')
                base=base.loc[base.rv.gt(0)]
                m=p.merge(base[['ticker','date','tp','rv','f','benchmark_loss']],on=['ticker','date'],suffixes=('','_b'),validate='one_to_one',how='outer')
                if m[[name,'f']].isna().any().any():raise ValueError('Несовпадение ключей бенчмарка')
                pd.testing.assert_series_equal(m.tp,m.tp_b,check_names=False)
                pd.testing.assert_series_equal(m.rv,m.rv_b,check_names=False)
                for period in ('full','full_bez2022'):
                    g=m if period=='full' else m.loc[m.date.dt.year.ne(2022)]
                    counts=g.groupby('ticker').date.transform('size')
                    differences=(g.benchmark_loss-metr.qlike(g[name],g.rv))/(17*counts)
                    d=differences.groupby(g.date).sum().sort_index()
                    dm=znach.dm(d.to_numpy(),h)
                    rows.append(dict(pravilo=name,h=h,period=period,benchmark=benchmark,**dm))
    table=pd.DataFrame(rows)
    for _,g in table.groupby(['pravilo','period']):
        table.loc[g.index,'p2_holm9']=znach.holm(g.p2)
        hg=g.loc[g.benchmark.eq('harj')]
        table.loc[hg.index,'p2_holm3_harj']=znach.holm(hg.p2)
    path=puti.REPO/'docs/plany/gibrid'/f'krug_{args.round}'/'DM_BENCHMARKS.csv'
    if args.check:pd.testing.assert_frame_equal(pd.read_csv(path),table,check_dtype=False,rtol=1e-10,atol=1e-12)
    else:table.to_csv(path,index=False)
    print(len(table),'сравнений',flush=True)


if __name__=='__main__':main()
