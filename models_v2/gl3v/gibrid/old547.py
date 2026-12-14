"""Export J0 of K550 at the same pre-registered cutoffs, without accessing scores."""
import sys
import pandas as pd
from . import shift547 as m


def run():
    path = m.ROOT/'precision_547'
    keys = pd.read_csv(path/'transfer.csv',usecols=['end','cut']).drop_duplicates()
    out = []
    for end,cut in keys.itertuples(index=False,name=None):
        data = m.prepare(end)
        tasks = m.order.fit(data,pd.Timestamp(cut)-2*m.BLOCK)[1]
        for (h,t),(_,_,params) in tasks.items():
            n,norm,_,_,fits = params
            beta,pg = fits[1]
            for j,((a,s),v) in enumerate(zip(norm,beta)):
                out.append((end,cut,h,t,22,j,a,s,v,pg,n))
    df = pd.DataFrame(out,columns='end cut h ticker k j mean std beta pg n'.split())
    assert not df.duplicated(list(df.columns[:6])).any()
    print(len(keys),len(df))
    m.day.save(path/'old.csv',df.to_csv(index=False),'--check' in sys.argv)


if __name__=='__main__':
    run()
