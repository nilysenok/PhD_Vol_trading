import numpy as np


def size(f,g):
    out = np.ones((3,len(f.ds),17))
    out[2]*=.75
    for d in range(1,len(f.ds)):
        risk = {}
        for j in range(17):
            if not f.fresh[d-1,j]:
                continue
            p = f.close[:d,j][f.fresh[:d,j]]
            if len(p)>=127:
                signs = []
                for i in range(len(p)-127,len(p)-1,21):
                    a = p[i:i+22]
                    slope = sum((10.5-k)*np.log(a[21-k]/a[k]) for k in range(11))/885.5
                    signs.append(slope>1e-12)
                if sum(signs)<5:
                    out[0,d,j] = .5
            if len(p)>=64:
                w = np.log(p[-63:]/p[-64:-1])**2
                s = [np.sqrt(np.mean(w[i:i+21])) for i in (0,21,42)]
                if max(s)>0:
                    out[1,d,j] = max(.25,np.mean(s)/(np.mean(s)+np.std(s)))
                    if f.seat[d,j]:
                        risk[j] = np.sqrt(w.mean())
        for j in risk:
            out[2,d,j] = .75*min(risk.values())/risk[j]
    return dict(zip('ABC',out))
