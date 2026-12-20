import numpy as np


def score(d):
    h = np.where(d['fresh'],np.round(d['hh'],12),np.nan)
    good = np.isfinite(h[-1])
    order = np.argsort(-np.where(good,h[-1],-np.inf),kind='stable')
    winners = [j for j in order[:3] if good[j] and h[-1,j]>0]
    inc = set(np.where(d['right'][-1])[0])
    depart = [i for i in order if i in inc and good[i] and i not in winners]
    incoming = [i for i in winners if i not in inc]
    compare = dict(zip(depart,incoming))
    veto = {k:[] for k in 'ABC'}
    for seat,new in compare.items():
        complete = len(h)>=5
        for p in h[-5:,seat]:
            for q in h[-5:,new]:
                complete &= bool(np.isfinite(p+q) and q>p)
        if not complete:
            veto['A'].append(seat)
        both = np.where(np.isfinite(h[:,seat])&np.isfinite(h[:,new]))[0]
        if len(both)<2 or not (h[both[-2:],new]>h[both[-2:],seat]).all():
            veto['B'].append(seat)
        series = d['c'][:,new][np.where(d['fresh'][:,new])[0][-127:]]
        previous = np.round(series[-1]/max(series),12)
        if previous<=h[-1,seat]<h[-1,new] and len(series)==127:
            veto['C'].append(seat)
    for k,j in zip('ABC','HGJ'):
        veto[j] = sorted(compare)[:len(veto[k])]
    out = {}
    for key,blocked in veto.items():
        selected = set(winners)
        for i in blocked:
            selected.remove(compare[i])
            selected.add(i)
        out[key] = np.where(good,np.isin(np.arange(17),list(selected)).astype(float),np.nan)
    return out
