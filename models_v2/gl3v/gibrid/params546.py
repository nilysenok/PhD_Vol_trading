"""K549. Export fit coordinates while checking identical early and final panels."""
from unittest.mock import patch
import sys
import pandas as pd
from . import krug546_548 as m
from .round_batch import guard


def export():
    guard(546,True,546)
    original = m.fit
    ends = {}
    seen = {}
    for year in ['2016-12-31','2018-12-31',*m.spell.ENDS.values()]:
        ends[id(m.prepare(year))] = year
    def capture(data,cut):
        ret = original(data,cut)
        key = ends[id(data)],cut.strftime('%Y-%m-%d')
        rows = []
        for (h,t),(_,_,params) in ret[1].items():
            n,norm,reduced,_,fits = params
            for k,(b,pg) in zip(m.K,fits):
                for j,((a,s),v) in enumerate(zip(reduced if k==63 else norm,b)):
                    rows.append((*key,h,t,k,j,a,s,v,pg,n))
        if seen.setdefault(key,rows)!=rows:
            raise ValueError('repeated fit differs')
        return ret
    with patch.object(m,'fit',capture):
        m.day.early(546,m,True)
        m.warmup()
        m.execute(546,True)
    fields = 'end cut h ticker k j mean std beta pg n'.split()
    out = pd.DataFrame([row for key in sorted(seen) for row in seen[key]],columns=fields)
    if out.duplicated(fields[:6]).any():
        raise ValueError('duplicate fit')
    print(len(seen),len(out),out.loc[out.k!=5,'pg'].max())
    m.day.save(m.ROOT/'precision_546/params.csv',out.to_csv(index=False),'--check' in sys.argv)


if __name__=='__main__':
    export()
