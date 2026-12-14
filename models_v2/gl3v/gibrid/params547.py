"""K550. Independently testable parameters of reweighting and transfer."""
from unittest.mock import patch
import sys
import pandas as pd
from . import shift547 as m
from .round_batch import guard


def export():
    guard(546,True,547)
    original = m.fit
    ends = {}
    seen = {}
    for year in ['2016-12-31','2018-12-31',*m.spell.ENDS.values()]:
        ends[id(m.prepare(year))] = year
    def capture(data,cut):
        ret = original(data,cut)
        key = ends[id(data)],cut.strftime('%Y-%m-%d')
        rows,transfer = [],[]
        for (h,t),(base,b,pg,_,_,_,move,_) in ret[1].items():
            n,norm = base[2][:2]
            for j,((a,s),v) in enumerate(zip(norm,b)):
                rows.append((*key,h,t,5,j,a,s,v,pg,n))
            transfer.append((*key,h,t,*move[:3]))
        if seen.setdefault(key,(rows,transfer))!=(rows,transfer):
            raise ValueError('repeated fit differs')
        return ret
    with patch.object(m,'fit',capture):
        m.day.early(547,m,True)
        m.spell.warmup()
        m.spell.execute(547,True)
    path = m.ROOT/'precision_547'
    path.mkdir(exist_ok=True)
    for i,(name,fields) in enumerate([('params','end cut h ticker k j mean std beta pg n'),
                                      ('transfer','end cut h ticker gamma gain mask')]):
        out = pd.DataFrame([row for key in sorted(seen) for row in seen[key][i]],columns=fields.split())
        if out.duplicated(fields.split()[:4 if i else 6]).any():
            raise ValueError('duplicate fit')
        print(name,len(seen),len(out))
        m.day.save(path/(name+'.csv'),out.to_csv(index=False),'--check' in sys.argv)


if __name__=='__main__':
    export()
