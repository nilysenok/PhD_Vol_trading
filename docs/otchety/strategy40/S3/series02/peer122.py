"""Separate issuer-excluded panels, then activation-based admission paths."""
import numpy as np
import pandas as pd


def features(g):
    width = g['k'].shape[1]
    obs = g['c'].reshape(-1,9,width)
    prices = pd.DataFrame(obs[:,-1]).where(np.isfinite(obs).all(1))
    steps = prices.diff()
    leader = (prices/prices.shift(20)).shift().to_numpy()
    a,b,c = (np.zeros(prices.shape,bool) for _ in 'ABC')
    regime = np.zeros_like(a,int)
    data = prices.to_numpy()
    gain = steps.to_numpy()
    for j in range(width):
        rest = steps.drop(columns=j)
        lose = (rest<0).sum(axis=1)>=9
        good = (rest>0).sum(axis=1)>=9
        regime[1:,j] = (good.astype(int)-lose.astype(int)).to_numpy()[:-1]
        ahead = lose&(steps[j]>0)
        a[1:,j] = ahead.rolling(5,min_periods=1).max().to_numpy()[:-1]
        latest = np.where(lose,np.arange(len(gain)),-1)
        for prev in range(len(gain)-1):
            month = latest[max(0,prev-4):prev+1].max()
            if month>=1 and gain[month,j]<0 and data[prev,j]>=data[month-1,j]:
                b[prev+1,j] = sum(data[prev,q]<data[month-1,q] for q in range(width) if j!=q)>=9
            if not gain[prev,j]>0:
                continue
            prior = [x for x in range(width) if x!=j and np.isfinite(leader[prev,x])]
            top = sorted(prior,key=lambda x:-leader[prev,x])[:3]
            if len(top)==3 and np.isfinite(gain[prev,top]).all():
                c[prev+1,j] = sum(gain[prev,q]<=0 for q in top)>=2
    return a,b,c,regime,(steps<0).sum(axis=1).to_numpy()>=9


def plan(g):
    allow,hold,stop,_,_ = features(g)
    out = {key:np.zeros_like(g['k']) for key in 'ABC'}
    for j,r in enumerate(g['right'].T):
        d = np.diff(np.r_[0,r,0])
        for begin,end in zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)):
            valid = np.flatnonzero(np.isfinite(g['o'][begin:end,j]))+begin
            t = np.r_[valid,end]
            active = np.diff(np.r_[0,g['k'][valid,j],0])
            on = np.where(active==1)[0]
            for i,(l,h,z) in enumerate(zip(on,np.where(active==-1)[0],np.r_[on[1:],len(valid)])):
                possible = np.where(allow[t[l:h]//9,j])[0]
                if not i or len(possible):
                    entry = t[l] if not i else t[l+possible[0]]
                    out['A'][entry:t[h],j] = True
                if not i or not stop[t[l]//9,j]:
                    out['C'][t[l]:t[h],j] = True
                done = np.where(~hold[t[h:z]//9,j])[0]
                length = h+done[0] if len(done) else z
                out['B'][t[l]:t[length],j] = True
    return out
