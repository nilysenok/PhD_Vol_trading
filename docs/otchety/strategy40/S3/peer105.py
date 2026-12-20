import numpy as np
import pandas as pd
from rules105 import evaluate


def one(t,c,k,month):
    v = pd.Series(c)
    views = np.stack([k,(v.diff(9)>0).values,(v>v.shift().rolling(27).median()).values],1)
    r = np.full((len(month),2,3),1/3)
    best = np.zeros(len(month),int)
    penalty = np.zeros(3)
    counts = [[],[],[]]
    trust = np.ones(3)
    previous = None
    end = np.searchsorted(t,np.arange(1,len(month)+1)*9)-1
    for i in range(len(month)):
        if not i or month[i]!=month[i-1]:
            chosen = next(j for j,p in enumerate(penalty) if p<=min(penalty)+1e-12)
        best[i] = chosen
        q = np.array([1+sum(a[-63:]) for a in counts])
        r[i,0],r[i,1] = trust/trust.sum(),q/q.sum()
        cur = end[i]
        if cur<27 or previous==cur:
            continue
        if previous is not None and c[cur]!=c[previous]:
            sign = c[cur]>c[previous]
            vote = views[previous]
            for j in range(3):
                right = int(sign==vote[j])
                if vote[j]!=vote[(j+1)%3] and vote[j]!=vote[(j+2)%3]:
                    trust[j] *= np.exp((2*right-1)/8)
                counts[j].append(right)
                if not right:
                    penalty[j] += abs(np.log(c[cur])-np.log(c[previous]))
        previous = cur
    amount = {'U':views.sum(1)/3}
    gate = {}
    for j,name in enumerate(('A','B')):
        z = (r[:,j,:][t//9]*views).sum(1)
        z2 = (r[:,j,:][np.maximum(0,t//9-1)]*views).sum(1)
        amount[name],amount[name+'2'] = np.minimum(1,z),np.minimum(1,z2)
    for lag,key in enumerate(('C','C2')):
        gate[key] = views[np.arange(len(c)),best[np.maximum(0,t//9-lag)]]
    for amt in amount.values():
        amt[:27] = 1.
        amt[~k] = 1.
    return amount,gate


def plan(f,g):
    return evaluate(g,one)
