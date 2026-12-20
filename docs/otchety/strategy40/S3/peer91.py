import numpy as np
from panel70 import o
from collections import deque


def size(f,g):
    ans = np.ones((3,len(f.ds),17))
    for j,key in enumerate(o.T):
        b = f.m.bars['D'][key]
        changes,gaps,support = deque(maxlen=21),deque(maxlen=126),deque(maxlen=10)
        value = [1.,1.,1.]
        i = 0
        for d in range(len(f.ds)):
            ans[:,d,j] = value
            if i>=len(b.c) or b.cal[i]!=d:
                continue
            support.append(b.l[i])
            if i:
                changes.append(np.sign(b.c[i]-b.c[i-1]))
                active = f.on[b.cal[i-1],j]
                gaps.append(int(b.o[i]<b.c[i-1]) if active else None)
            if len(changes)==21:
                n = len(changes)-changes.count(0)
                value[0] = max(.4,min(1,changes.count(1)*5/(3*n))) if n else 1.
            if len(gaps)==126:
                eligible = len(gaps)-gaps.count(None)
                value[1] = .5 if eligible>=12 and gaps.count(1)>gaps.count(0) else 1.
            if len(support)==10:
                value[2] = .5 if b.c[i]>np.exp(.05)*min(support) else 1.
            i += 1
    return dict(zip('ABC',ans))
