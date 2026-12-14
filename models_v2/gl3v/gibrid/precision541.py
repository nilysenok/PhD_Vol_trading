"""K544A. Measure loss differences before rounding the two multiplicative factors."""
import math
import sys
import numpy as np
import pandas as pd
from . import edge541 as m
from .edge541 import day,ROOT,K,PRIMARY,COMMON,spell


def difference(r,a,b):
    # r=Y/D. Keep even a nonzero log-shift whose exponential rounds to 1.
    d = a-b
    return math.fsum(r*np.exp(-b)*np.expm1(-d)+d)/len(r)


def signs(branch):
    year = day.VAL[branch]
    data = m.prepare(f'{year}-12-31')
    cut = pd.Timestamp(year,1,1)
    model = m.fit(data,cut,True)
    _,z,_ = data
    for h,g in z[(z.date>=cut)&(z.tp.dt.year==year)&(z.y>0)].groupby('h'):
        out = m.adjust(g,h,model,True)[0]
        def ql(s):
            r = g.y/s
            return (r-np.log(r)-1).groupby(g.ticker).mean()
        for k,name,controls in zip(K,PRIMARY,[['R'],['negative','peers'],['skip']]):
            base = out[f'd{k}']
            for ctrl in ['D',*controls]:
                f = out[ctrl] if ctrl!='D' else base
                rounded = ql(out[k])-ql(f)
                for t,b in g.groupby('ticker'):
                    params = model[1][h,t][2]
                    def raw(x):
                        if x=='D':
                            return np.zeros(len(b))
                        return spell.predict(m.design(b,x),b[x].to_numpy(),params[x])[0]
                    u,v = raw(name),raw(ctrl)
                    D = base.loc[b.index].to_numpy()
                    np.testing.assert_array_equal(D*np.exp(u),out.loc[b.index,k])
                    np.testing.assert_array_equal(D*np.exp(v),f.loc[b.index])
                    delta = difference(b.y.to_numpy()/D,u,v)
                    yield dict(branch=branch,h=h,k=k,variant=ctrl,ticker=t,delta=delta,
                               rounded=rounded[t],win=int(delta<0),old_win=int(rounded[t]<0))


if __name__=='__main__':
    data = pd.DataFrame([r for branch in ('full','T2019') for r in signs(branch)])
    keys = ['branch','h','k','variant']
    old = pd.read_csv(ROOT/'early_541/placebo.csv').set_index(keys).names.sort_index()
    totals = data.groupby(keys)[['win','old_win']].sum()
    assert len(data)==714 and len(totals)==42 and totals.old_win.equals(old)
    out = ROOT/'precision_541'
    out.mkdir(exist_ok=True)
    day.save(out/'signs.csv',data.to_csv(index=False),'--check' in sys.argv)
    print(data[data.win.ne(data.old_win)].to_string(index=False))
    print(totals.loc[totals.win.ne(totals.old_win)])
