"""Independent sequential block scanner and first-crossing search."""
import numpy as np
from collections import deque


def signals(o,h,l,c,end):
    rows = np.where(~np.isnan(c))[0]
    price = np.log(c[rows])
    answer = {}
    def pack(name,values):
        arr = np.array(values).reshape(-1,3)
        answer[name] = rows[arr[:,0].astype(int)],arr[:,1].astype(bool),arr[:,2].astype(bool)
    for name in ('A','A2'):
        hist = deque(maxlen=3)
        distance = 0.
        out = []
        for i in range(1,len(price)):
            distance += abs(price[i]-price[i-1])
            if (i+1)%9 or (name=='A' and distance<.04):
                continue
            if len(hist)==3:
                out.append((i,price[i]>max(v[0] for v in hist),price[i]<min(v[1] for v in hist)))
            b = price[i-8:i+1]
            hist.append((max(b),min(b)))
            distance = 0.
        pack(name,out)
    for name in ('B','B2'):
        level,at,out = None,45,[]
        scale = np.linalg.norm(np.diff(price[:46]))/np.sqrt(5.)
        for t in range(46,len(price)):
            if name=='B2':
                if t%9:
                    continue
            elif scale>0 and abs(price[t]-price[at])<=scale:
                continue
            if name=='B2' or scale>0:
                if level is not None:
                    out.append((t,price[t]>level,price[t]<level))
                level = price[t]
            at = t
            scale = np.linalg.norm(np.diff(price[t-45:t+1]))/np.sqrt(5.)
        pack(name,out)
    bottom, peak, out = [],[],[]
    start = 0
    while start < len(price):
        floor = len(bottom)==len(peak)
        seq = price[start:]
        limits = np.minimum.accumulate(seq) if floor else np.maximum.accumulate(seq)
        crossed = np.where(abs(seq-limits)>=.02)[0]
        if not len(crossed):
            break
        t = crossed[0]
        start += t
        (bottom if floor else peak).append(limits[t])
        if floor:
            out.append((start,len(peak)>1 and peak[-2]<peak[-1] and bottom[-2]<bottom[-1],False))
        else:
            out.append((start,False,len(peak)>1 and peak[-2]>peak[-1]))
    pack('C',out)
    out = []
    for t in range(17,len(price),9):
        x,y = price[t-17:t-8],price[t-8:t+1]
        out.append((t,max(y)>max(x) and min(y)>min(x),max(y)<max(x)))
    pack('C2',out)
    return answer
