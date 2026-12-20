import numpy as np
import pandas as pd
from panel70 import demand
import liquid


def estimates(x):
    d = len(x)//9
    field = x.reshape(d,-1)
    rolled = {}
    for j in range(field.shape[1]):
        valid = pd.Series(field[:,j]).dropna()
        rolled[j] = valid.rolling(20).median().reindex(np.arange(d)).ffill().shift()
    med = pd.DataFrame(rolled).to_numpy().reshape(x.shape)
    hour = np.arange(len(x))%9
    return med[np.arange(len(x))-hour+np.where(hour<7,hour+2,0)]


def plan(f,g):
    v = estimates(g['v']*g['c'])
    spread = estimates(np.log(g['h']/g['l']))
    eligible = g['k'] & g['right']
    obs = np.isfinite(g['o'])
    known = np.isfinite(v)&np.isfinite(spread)&(v>0)
    use = eligible&obs
    demand(known[use].all() and np.isfinite(g['v'][obs]).all(),'coverage 97')
    if 'windows' in liquid.manifest:
        liquid.manifest['windows'] = {k:[int(use.sum())]*2 for k in 'ABC'}
    rows = np.arange(len(eligible))[:,None]
    last = np.maximum.accumulate(np.where(eligible,-1,rows),axis=0)
    # First observed close since the last break.
    prev = np.maximum.accumulate(np.where(use,rows,-1),axis=0)
    prior = np.vstack((np.full((1,v.shape[1]),-1),prev[:-1]))
    first = np.maximum.accumulate(np.where(use&(prior<=last),rows,-1),axis=0)
    a = ~known|(v>=1e7)
    b = (~known|(spread<=.008))&(rows-first<9)&use
    c = np.where(known,np.minimum(1,v/5e7),1.)
    return {'C':c},{'A':a,'B':b}


def prepare(f,g):
    liquid.prepare(f,g)
    liquid.manifest['executed_market'] = g['v']*g['c']
