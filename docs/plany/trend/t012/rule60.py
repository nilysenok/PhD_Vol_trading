from common import *

def r60(f,case):
    def score(i,j):
        if not f.fresh[i-64:i,j].all():return
        r=np.diff(np.log(f.close[i-64:i,j]),axis=0)
        if np.max(abs(r))>np.log(2):return
        if case=='A':return r.sum(0)/np.maximum(abs(r).sum(0),1e-20)
        if case=='B':return -(np.minimum(r,0)**2).mean(0)
        return np.median(np.lib.stride_tricks.sliding_window_view(r,5,axis=0).sum(-1),axis=0)
    return pairs(f,score)
