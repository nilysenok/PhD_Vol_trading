"""Numerical audit of first failed 2021 boundary. Comparisons on the same permitted history."""
import krug529 as k
from krug529 import np,pd
from rolling529 import rolling


def check():
    k.FINAL_APPROVED=True
    raw=k.read_raw('2025-12-31')
    cut=pd.Timestamp('2021-10-01')
    date=pd.Timestamp('2021-11-25')
    rows=raw[raw.date.lt(cut)].copy()
    inputs=k.control.pairs(rows)
    query=k.control.features(raw,pd.DataFrame(dict(ticker=['HYDR'],date=[date],h=1)))
    print('longdouble mantissa',np.finfo(np.longdouble).nmant)
    for calc in (k.five,rolling):
        p=calc(rows,inputs)
        a,n,b=k.fit(p,cut)[1]
        q=calc(raw,query)
        model=k.limits(q,a)
        print(calc.__name__, 'B5',repr(q.B5.iloc[0]), 'estimate',repr(model[0][0]*b[2]),'b',repr(b[2]))
        z=p.loc[p.tp.lt(cut)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.eq(1)&~(p.ticker.eq('IRAO')&p.tp.eq(k.BAD))]
        f,l,u=k.limits(z,a)
        r=z.rv.to_numpy()/f
        active=(l<b[2])&(u>b[2])
        den=17+active.sum()
        assert active.sum()==910
        print('free sum',k.fsum(r[active]),'n',len(r),'den',den)
        for style in ('stable','quicksort'):
            enter=np.argsort(l,kind=style)
            exit_=np.argsort(u,kind=style)
            left=r[enter[l[enter]<b[2]]].astype(np.longdouble)
            right=r[exit_[u[exit_]<b[2]]].astype(np.longdouble)
            forecast=(left.cumsum()[-1]-right.cumsum()[-1]+17)/den
            print(style,'subtracted',repr(forecast),'predicted level',repr(forecast*model[0][0]))
        print('sum derivative direct',k.fsum((b[2]-r[active]))+17*(b[2]-1))
        saved=.0004072648750865924/model[0][0]
        print('sum derivative inferred',k.fsum((saved-r[active]))+17*(saved-1))


if __name__=='__main__':check()
