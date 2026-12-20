import numpy as np
import pandas as pd


def calendar(table,cal,session,names,tax):
    result = np.zeros((2,*session.shape))
    for row in table.itertuples(index=False):
        if row.ticker not in names or row.godna_korr!=1 or row.dps<=0:
            continue
        rec = np.datetime64(row.record,'D')
        if rec>cal[-1]:
            continue
        limit = (cal<=rec).sum()-3
        if limit<0:
            continue
        j = list(names).index(row.ticker)
        if not session[:limit+1,j].any() or not session[limit+1:,j].any():
            continue
        t = limit+1+int(np.argmax(session[limit+1:,j]))
        result[0,t,j] += row.dps*tax
        if row.godna==1 and pd.notna(row.announce) and np.datetime64(row.announce,'D')<=cal[limit]:
            result[1,t,j] += row.dps*tax
    return result


def signals(t,o,h,l,c,k,d):
    out = {}
    for suffix in ('','2'):
        q = d if not suffix else d*0
        y = pd.Series(np.log1p(q/o)).cumsum().to_numpy()
        hi = pd.Series(np.log(h)+y).shift().rolling(50).max()
        lo = pd.Series(np.log(l)+y).shift().rolling(50).min()
        x = np.log(c)+y
        up = (x-hi).to_numpy()[50:]>np.log1p(1e-12)
        down = (x-lo).to_numpy()[50:]<np.log1p(-1e-12)
        out['A'+suffix] = t[50:],up,down
        z = pd.Series(q).cumsum()+c
        center = z.shift().rolling(18).median()
        up = ((z-center-.015*c>1e-12)&(z.diff(18)>1e-12)).to_numpy()[18:]
        down = (center-z-.015*c>1e-12).to_numpy()[18:]
        out['B'+suffix] = t[18:],up,down
        ready = np.zeros(len(t),bool)
        wait = None
        for i in range(len(t)):
            if not k[i]:
                wait = None
            elif i and q[i]>0 and o[i]<c[i-1]-1e-12 and o[i]+q[i]>=c[i-1]-1e-12:
                wait = h[i]
            elif wait is not None and c[i]>wait+1e-12:
                wait = None
            ready[i] = k[i] and wait is None
        out['C'+suffix] = t,ready,~ready
    return out
