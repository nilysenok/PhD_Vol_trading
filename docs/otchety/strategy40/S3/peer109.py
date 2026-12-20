import numpy as np
import pandas as pd


def plan(f,g):
    state = {k:np.zeros_like(g['k']) for k in ('D','F')}
    seat = {k:np.zeros_like(f.seat) for k in ('B','B2','C','C2')}
    observed = pd.DataFrame(np.where(f.fresh,f.close,np.nan))
    growing = np.zeros_like(f.fresh)
    for j in range(17):
        v = observed[j].dropna()
        direction = (v-v.rolling(20).mean()>1e-12).astype(int).reindex(observed.index).ffill().shift().fillna(0)
        state['D'][:,j] = np.repeat(direction.values,9)
        growing[v.index,j] = v.diff(5)>0
        p = np.flatnonzero(np.isfinite(g['c'][:,j]))
        h,l,c = [pd.Series(g[k][p,j]) for k in ('h','l','c')]
        up = (c>h.shift().rolling(36).max()).values
        down = (c<l.shift().rolling(18).min()).values
        choice = pd.Series(np.where(up,1.,np.where(down,0.,np.nan)),index=p)
        state['F'][:,j] = choice.reindex(np.arange(len(g['o']))).ffill().fillna(0).to_numpy()
    start = {}
    weeks = f.ds.to_period('W-SUN')
    for i in range(1,len(f.ds)):
        for t in range(i*9-9,i*9):
            for j,on in enumerate(g['k'][t]):
                if on:
                    start.setdefault(j,t)
                else:
                    start.pop(j,None)
        if not f.row[i]:
            continue
        for label in ('C','C2'):
            keep = [j for j in start if seat[label][i-1,j]]
            options = [j for j in start if j not in keep and growing[i-1,j]]
            priority = 1 if label=='C' else -1
            options.sort(key=lambda j:(priority*start[j],j))
            seat[label][i,(keep+options)[:3]] = True
        if f.row[i-1] and weeks[i]==weeks[i-1]:
            seat['B'][i] = seat['B'][i-1]
            seat['B2'][i] = seat['B2'][i-1]
            continue
        if i<61 or not all(g['aligned'][i-60:i+1]):
            continue
        idx = g['lag_index'][i-60:i+1]
        r = np.log(idx[1:]/idx[:-1])
        if r.var()<=1e-14:
            continue
        scores = {'B':[],'B2':[]}
        for j in range(17):
            prices = observed[j].values[i-61:i]
            if not np.isfinite(prices).all():
                continue
            b = np.cov(r,np.log(prices[1:]/prices[:-1]),ddof=0)[0,1]/r.var()
            y = np.log(prices[-1]/prices[-21])
            adj = y-b*np.log(idx[-1]/idx[-21])
            for name,z in [('B',min(y,adj)),('B2',y)]:
                value = round(float(z/4),12)
                if value>.001:
                    scores[name].append((-value,j))
        for name in scores:
            for _,j in sorted(scores[name])[:3]:
                seat[name][i,j] = True
    return state,seat
