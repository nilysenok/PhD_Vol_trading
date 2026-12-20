import numpy as np


def signals(o,h,l,c,k,end):
    starts = np.flatnonzero(k&~np.r_[False,k[:-1]])
    stops = np.flatnonzero(~k&np.r_[False,k[:-1]])
    arms = {key:k.copy() for key in 'ABC'}
    for t,b in zip(starts,np.r_[stops,len(k)]):
        u = h[t-50:t].max()
        p = c[t:b]
        under = p<u
        a = np.flatnonzero(under[3:]&under[2:-1])
        if len(a):
            arms['A'][t+3+a[0]:b] = False
        d = np.log(p/u)
        norm = np.sqrt(np.cumsum(np.diff(np.r_[0.,d])**2))
        flip = np.flatnonzero((~under[:-1])&under[1:]&(d[1:]<=-.5*norm[1:]))
        if len(flip):
            arms['B'][t+1+flip[0]:b] = False
        if under.any():
            a = t+np.argmax(under)
            arms['C'][a:b] = False
            if a+6<b:
                low,high = l[a+1:a+6].min(),max(u,h[a+1:a+6].max())
                fail = np.where(c[a+6:b]<low)[0]
                stop = a+6+fail[0] if len(fail) else b
                ok = np.where(c[a+6:stop]>high)[0]
                if len(ok):
                    arms['C'][a+6+ok[0]:stop] = True
    return {key:(a,~a) for key,a in arms.items()}
