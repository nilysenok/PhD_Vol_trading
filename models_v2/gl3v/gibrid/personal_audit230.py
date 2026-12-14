"""Диагностика весов по карточке AUDIT_PERSONAL_230."""
import argparse
import numpy as np
import pandas as pd

from .g005_outputs import ROOT,DATA
from .krug159_161 import source
from .krug150_152 import ENDS


def stats(p):
    for w,f in ((p.w,p.H152_P22),(p.Wnew,p.H230_P22)):
        if not w.between(0,1).all():
            raise ValueError('Вес вне симплекса')
        np.testing.assert_allclose(p.C*p.M*w*p.f_harj+p.C*p.M*(1-w)*p.L+p.C*p.D,
                                   f,rtol=2.e-15,atol=0.)
    d = (p.w-p.Wnew).abs()
    res = dict(N=len(p),w=p.w.mean(),Wnew=p.Wnew.mean(),abs_delta=d.mean(),
               active=(p.w>1.e-12).mean(),active_new=(p.Wnew>1.e-12).mean(),
               changed=(d>1.e-12).mean(),C=p.C.mean(),std_C=p.C.std(ddof=0))
    for j,key in [(1,'jump'),(2,'volume'),(4,'dividend')]:
        u = p.C[(p.state&j)>0]
        res['N_'+key] = len(u)
        res['C_'+key] = u.mean()
    return res


def audit(check):
    rows,summary = [],[]
    for period in ENDS:
        for h in (1,5,22):
            p = pd.read_parquet(DATA/f'krug_230/H230_P22_{period}_h{h}.parquet')
            old = source(period,h)
            pd.testing.assert_frame_equal(p[old.columns],old,check_exact=True)
            z = pd.DataFrame([dict(period=period,h=h,ticker=t,**stats(g))
                              for t,g in p.groupby('ticker')])
            if len(z)!=17 or z.N.sum()!=len(p):
                raise ValueError('Покрытие')
            rows.append(z)
            summary.append(dict(period=period,h=h,w_min=z.w.min(),w_max=z.w.max(),
                                new_min=z.Wnew.min(),new_max=z.Wnew.max(),
                                abs_delta=(p.w-p.Wnew).abs().mean(),papers=(z.changed>0).sum()))
    out = ROOT/'audit_personal_230'
    out.mkdir(exist_ok=True)
    for name,d in [('papers',pd.concat(rows)),('summary',pd.DataFrame(summary))]:
        dest = out/f'{name}.csv'
        body = d.to_csv(index=False)
        if check or dest.exists():
            if body!=dest.read_text():
                raise ValueError(dest)
        else:
            with dest.open('x') as f:
                f.write(body)


if __name__=='__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--check',action='store_true')
    audit(arg.parse_args().check)
