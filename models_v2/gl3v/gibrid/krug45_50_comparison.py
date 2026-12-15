"""Сравнение с одинаковой унаследованной добавкой H44_W75."""
import argparse
import pandas as pd
from . import puti,metr,compact519


def calculate(n):
    root=puti.REPO/'data/regen/gl3v_gibrid'
    doc=puti.REPO/f'docs/plany/gibrid/krug_{n}'
    rez=pd.read_csv(doc/'REZ.csv');rows=[]
    for rec in rez.itertuples():
        period='full' if rec.period=='full_bez2022' else rec.period
        path=root/f'krug_{n}/{rec.pravilo}_{period}_h{rec.h}.parquet'
        if n>=588:
            from .compact588 import read_registered
            p=read_registered(path)
        else:
            p=compact519.read(path) if n>=519 else pd.read_parquet(path)
        base=pd.read_parquet(root/f'krug_44/H44_W75_{period}_h{rec.h}.parquet')
        pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],base[['ticker','date','tp','rv']])
        p['with_dividend']=base.H44_W75
        if rec.period=='full_bez2022':p=p.loc[p.date.dt.year.ne(2022)]
        years=(2019,2019) if rec.period=='T2019' else ((2017,2026) if rec.period=='extended' else (2017,2025))
        without=metr.m17(p,'baseline',years);with_div=metr.m17(p,'with_dividend',years)
        rows.append(dict(h=rec.h,period=rec.period,pravilo=rec.pravilo,m17=rec.m17,baseline_without_dividend=without,baseline_H44_W75=with_div,delta_without_dividend=rec.m17-without,delta_H44_W75=rec.m17-with_div))
    tables={'BASELINE_COMPARISON':pd.DataFrame(rows)}
    if n==45:
        p=pd.read_parquet(root/'krug_45/H45_T252_full_h22.parquet');b=pd.read_parquet(root/'krug_44/H44_W75_full_h22.parquet')
        p['H44_W75']=b.H44_W75;out=[]
        for label,mask in [('2022',p.date.dt.year.eq(2022)),('full_bez2022',p.date.dt.year.ne(2022)),('full',p.date.notna())]:
            g=p.loc[mask];window=(2022,2022) if label=='2022' else (2017,2025)
            a=metr.m17(g,'H45_T252',window);bb=metr.m17(g,'H44_W75',window)
            out.append(dict(period=label,h=22,H45_T252=a,H44_W75=bb,delta=a-bb,n=len(g)))
        tables['COMPARISON_2022']=pd.DataFrame(out)
    return doc,tables


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round',type=int)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.round<588 and args.round not in (*range(45,54),55,56,*range(60,90),*range(93,588)):
        parser.error('Unsupported round')
    doc,tables=calculate(args.round)
    for name,t in tables.items():
        path=doc/f'{name}.csv'
        if args.check:pd.testing.assert_frame_equal(pd.read_csv(path),t,check_dtype=False,rtol=1e-10,atol=1e-12)
        else:t.to_csv(path,index=False)


if __name__=='__main__':main()
