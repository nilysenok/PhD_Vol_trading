"""Classify source appointments lost to a longer embargo. No reselection."""
import numpy as np


def summarize(p,long,short):
    history={(int(r['day']),r['j']):r for r in long}
    names=['edge','refusal','sold','busy']
    out={name:np.zeros((2,3),np.int64) for name in names}
    assert set(history)<={(int(r['day']),r['j']) for r in short}
    for r in short:
        d,j=int(r['day']),r['j']
        if (d,j) in history:
            continue
        if d+8>=len(p.days):
            cause='edge'
        else:
            a,=[history[t,j] for t in range(d-8,d) if (t,j) in history]
            cause='refusal' if not a['q'] else 'sold' if int(a['day'])+a['sell']//54<d else 'busy'
        out[cause][int(d>=p.split)]+=[1,r['q']>0,r['net']]
    return {name:dict(n=v[:,0],filled=v[:,1],net=v[:,2]/100) for name,v in out.items()}
