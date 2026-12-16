"""Independent exact-ray gradient root and objective, using scipy brentq."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logsumexp,softmax

BASE=Path(__file__).resolve().parents[1]/'deep_827'


def evaluate(t,a,r,g,norm):
    value=11*norm*t*t;gradient=22*norm*t
    for key in set(g):
        z=g==key;v=a[z];lr=np.log(r[z]);w=softmax(lr-t*v)
        value+=len(v)*(logsumexp(lr-t*v)-logsumexp(lr))+t*sum(v)
        gradient+=sum(v)-len(v)*np.dot(w,v)
    return value,gradient


def main():
    table=pd.read_csv(BASE/'ray.csv');results=[]
    for row in table.itertuples():
        with np.load(BASE/f'input_{row.branch}_{row.h}.npz') as data:
            a,r,g,norm,upper=[data[k] for k in ('a','rho','group','norm','tmax')]
        f=lambda t:evaluate(t,a,r,g,norm)
        if f(0)[1]>=0:t=0.
        elif f(upper)[1]<=0:t=float(upper)
        else:t=brentq(lambda q:f(q)[1],0,float(upper),xtol=1e-12)
        one=f(1)[0];best,derivative=f(t)
        values=dict(tmax=float(upper),t=t,one=one,best=best,derivative=derivative,
                    remaining=one-best,omitted=(one-best)/(-best) if best<0 else 0.)
        for field,value in values.items():
            np.testing.assert_allclose(value,getattr(row,field),atol=1e-9,rtol=1e-9)
        results.append(dict(branch=row.branch,h=row.h,**values))
    pd.DataFrame(results).to_csv(Path(__file__).with_name('ray.csv'),index=False)
    Path(__file__).with_name('validation.json').write_text(json.dumps(dict(rows=len(results),passed=True))+'\n')
    print(pd.DataFrame(results).to_string(index=False))


if __name__=='__main__':main()
