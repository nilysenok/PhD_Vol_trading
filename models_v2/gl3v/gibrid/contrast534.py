"""K537 §23. Changes due to removal of an unavailable attendance indicator."""
import sys
import pandas as pd
import numpy as np
from .deep_round import forecast, source, ROOT, save, K


def compare(p,old,new):
    delta = (old-new).abs()
    changed = delta.gt(1.e-12)
    shift = p.rv*(1/new-1/old)+np.log(new/old)
    assert np.isfinite(shift).all() and p.ticker.nunique()==17
    return dict(n=len(p),changed=int(changed.sum()),
                first=p.loc[changed,'date'].min(),maximum=delta.max(),
                dq=shift.groupby(p.ticker).mean().mean())


def changes():
    for period in ('full','T2019','extended'):
        for h in (1,5,22):
            p = source(period,h)
            for k in K:
                a,b = [forecast(n,k,period,h,p) for n in (532,534)]
                for label in ([period,'full_bez2022'] if period=='full' else [period]):
                    keep = p.date.dt.year.ne(2022) if label!=period else p.date.notna()
                    yield dict(period=label,h=h,k=k,**compare(p[keep],a[keep],b[keep]))


if __name__=='__main__':
    df = pd.DataFrame(changes())
    keys = ['period','h','k']
    def scores(n):
        d = pd.read_csv(ROOT/f'krug_{n}/REZ.csv',float_precision='round_trip')
        return d.assign(k=d.pravilo.str.split('_P').str[-1].astype(int)).set_index(keys).m17
    np.testing.assert_allclose(df.set_index(keys).dq.sort_index(),
        (scores(534)-scores(532)).sort_index(),rtol=0,atol=2.e-15)
    save(ROOT/'deep_534/CALENDAR.csv',df.to_csv(index=False),'--check' in sys.argv)
